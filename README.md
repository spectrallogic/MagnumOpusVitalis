# Magnum Opus Vitalis

One add-on for a frozen open-source language model. Emotion, memory, relationships, and a layered subconscious are not separate features beside each other. They are one life, in the model's own hidden space, and the part that surfaces is written back through a gate that starts at zero.

![Vitalis](images/Vitalis.png)

This is an engineering system. It does not feel, and it is not a demonstration of sentience, consciousness, or human emotion. A direction in a residual stream is a useful handle on a model's computations. It is not a feeling. The aim is narrower and testable: keep state between turns, read it out of the host model's geometry, and let that state change the next forward pass by activation steering rather than by a label in the prompt.

## The idea

Alan Hourmand's request was to overlay any open-source causal language model — Llama, Qwen, Mistral, Gemma, and the smaller instruct models you can actually run — and use that model's own hidden states as the ground of an inner life.

Four mechanisms:

1. **Emotion is a vector, and it moves like pressure.** Directions are extracted from the host. A pressure field in that same space integrates forces from events, memories, and background thoughts. Momentary emotion tracks the pressure with its own onset and drop-off. Mood is a slower reading of the momentary state. The blend steers generation.
2. **Emotion changes memory.** How strongly something is stored depends on the magnitude and valence of the feeling at encoding. Recall is easier for traces that match the current feeling, and recalling a trace pushes some of that old feeling back into the pressure field.
3. **Forgetting is a curve, not a delete flag.** Strength decays exponentially. The time constant grows with a significance score made of emotional magnitude, novelty, relevance, and rehearsal. Trivial traces fall through a floor. Significant ones stay.
4. **A subconscious runs under the conscious model, and emotion runs through every layer of it.** The bottom layer holds memories, noise, and links between people, events, and ideas. The next layer mixes those pieces into several possible futures; emotional pressure decides which pieces are drawn and how much noise is added. Filters above that keep only what survives accuracy, benefit, risk, and affect. One or two thoughts surface. Together with the current feeling they steer the host. What was surfaced feeds back into memory and into the pressure field. Imagined blends of two memories are stored and labeled as imagined.

The overlay has no trained weights. For a hidden size of 4096 and nine emotions it is one direction matrix, a valence axis, and a neutral baseline: about 360 KB. It loads in milliseconds once the basis has been extracted. Extracting the basis is one batched pass over a few dozen prompts, cached per model and layer.

## Architecture

```
                    frozen causal LM  (weights never updated)
                    early block          mid block         last block
                       │                    │                  ▲
                       │ frozen orth.       │ frozen           │ write gate
                       │ projection         │ linear tap       │ starts at 0
                       ▼                    ▼                  │
            encode(text) ──────────► hidden state h ───────────┤
                       │                                       │
                       ▼                                       │
              appraise onto the emotion basis                  │
                       │                                       │
                       ▼                                       │
            ┌──── pressure P(t), momentary a(t), mood m(t) ────┤
            │ onset, decay, blend, conflict                    │
            └────────────┬─────────────────────────────────────┘
                         │ emotion weights the store
                         ▼
            ┌──── substrate (persists) ────────────────────────┐
            │ memories, with salience decay                    │
            │ links: people — events — ideas, same decay       │
            │ noise                                            │
            └────────────┬─────────────────────────────────────┘
                         │ pressure picks the pieces
                         │ and how much noise is mixed in
                         ▼
            ┌──── futures: several candidate thoughts ─────────┐
            └────────────┬─────────────────────────────────────┘
                         │ each filter passes survivors only
                         ▼
                  accuracy → benefit → risk → affect
                         │
                         ▼
                  one or two thoughts surface
                         │
                         ▼
         life vector = emotion + surfaced thoughts + recall
                         │
                         ▼
         h_last ← h_last + gate · RMS(h) · RMSNorm(life + correction)
```

The conscious model is the frozen LM. It is steered by the life vector. It is not shown the candidates the filters threw away, and emotion words are not written into the prompt. A surfaced thought also pushes back on the pressure field, and a link it used is rehearsed, so the loop closes.

Engine time moves when you call `elapse` or `dwell`, and, in the chat loop, by the wall clock between messages. There is no hidden thread competing with the model lock. A simulated hour is a loop over a handful of vectors.

## Emotion as pressure

Let the host hidden size be `d`. The basis is a set of unit directions `e_i` in `R^d`, one per named channel, plus an optional valence direction. They are normalized and **not** orthogonalized. The Gram matrix `G_ij = ⟨e_i, e_j⟩` is the host's geometry: which of these probes the model itself treats as aligned or opposed.

Each direction is a difference of means at one transformer block:

```
e_i  =  normalize( mean(h | emotion i) − mean(h | the other emotions) )
valence = normalize( mean(h | pleasant) − mean(h | unpleasant) )
```

One versus the rest, not emotion-minus-neutral, and not emotion-minus-its-opposite. Joy is not defined as the negation of sadness. On Qwen2.5-1.5B a neutral contrast pointed every emotion the same way at every layer that was probed (the smallest cosine was still about +0.22): the big difference was "affective wording versus a flat sentence," and all nine classes share it. Subtracting the other emotions removes that shared axis. Whatever opposition is left is the model's. The neutral mean is still the centering baseline, so an ordinary sentence is not emotional merely for being a sentence. The scale stored with each direction is the size of the one-versus-rest difference, so a class mean projects near 1 on its own direction.

### The field

`P(t)` lives in the same `R^d` as `h`. Events, recalled memories, and subconscious thoughts are forces. Between forces, pressure dissipates:

```
dP/dt = −γ P + F(t)
γ = ln(2) / half_life          (default half-life 6 seconds)
```

The load is the least-squares coordinate of `P` on the basis, `u = G⁺ E P`. On an orthonormal basis that is the dot product `⟨P, e_i⟩`. When directions overlap, a shared component is split across them. Raw dots would hand that component to every channel, and a basis whose probes all point the same way — which is what a small model often produces — would saturate the whole catalog at once. The momentary intensity does not copy the load. It tracks a saturating reading of it, quickly on the way up and on its own clock on the way down:

```
s_i = tanh(β u_i)

da_i/dt = (s_i − a_i) / τ_i  +  (W · max(a, 0))_i

τ_i = onset_i    if s_i > a_i
      decay_i    otherwise
```

`W` is lateral inhibition from the Gram matrix. Only a positive activation inhibits its opponents. A negative coordinate means "pressure against this direction"; it does not excite the others.

```
W_ij = −κ · max(0, −G_ij)    for i ≠ j, and 0 on the diagonal
```

Conflict is the same geometry, as a scalar you can print:

```
conflict = Σ_{i<j} max(0, −G_ij) · max(0, a_i) · max(0, a_j)
```

Perfect opposites (`G = −1`) cannot both have a positive load, so they do not pretend to be a conflict. An angle near 120° (cosine −0.5) can, and the lab in the demo shows both.

Mood is a slow leaky reading of the momentary state:

```
dm/dt = (a − m) / τ_mood          (default 75 seconds)
```

What steers the model is a convex blend, so a spike is mostly momentary and whatever remains after the spike is mood:

```
c = (1 − ω) a + ω m
v = Σ_i c_i e_i
```

Default `ω` is 0.35. Onset and decay are per channel and are **engineering choices**, not measurements: fear and surprise are fast, sadness and affection and calm are slow. They live in `vitalis/channels.py` and can be replaced. `vitalis.timescale.estimate_decay_tau` will read an AR(1) time constant back out of a series the field has actually produced (`τ = −dt / log ρ`). It returns nothing if the series is too short or too flat.

Anything in `P` orthogonal to every named direction is reported as unnamed pressure. The catalog does not cover the space.

### From a sentence to a force

The host encodes the user turn at the same block the basis was extracted from. The last non-padding token is the state. Steering is off during that read.

```
z = clip( E (h − baseline) / scale , −4, 4 )
F = appraisal_gain · (z @ E)
```

`z_i ≈ 1` means "about as aligned with channel i as the prompts that defined it." Content orthogonal to the basis does not push the field. It still becomes the memory key and the subconscious's context, so topic and feeling are not the same vector.

## Memory

A trace stores a key in the baseline-centered hidden space (the neutral mean from extraction subtracted, then normalized), the emotion coordinate at encoding, the latent feeling `a @ E`, and a scalar significance. Centering matters: on a 135M model the raw last-token states of unrelated sentences have cosine around 0.8, so recall would fire on everything. After subtracting the neutral baseline those cosines fall into a range where a threshold can mean something.

```
arousal    = ||a||
novelty    = 1 − max_j cos(key, key_j)     (1 if the store is empty)
relevance  = max(0, cos(key, previous context))
valence    = ⟨a @ E, e_valence⟩            or a · prior, if no valence axis was extracted

sig = w_a·arousal + w_n·novelty + w_v·|valence| + w_r·relevance + w_h·rehearsals
```

Both strong pleasant and strong unpleasant events last. The sign of valence is kept for recall; the curve uses the absolute value. That is the arousal effect, with a smaller valence term beside it, not a claim about human memory research beyond the shape of the curve.

Stability and strength:

```
τ(sig) = min(τ_max, τ_min · exp(λ · sig))
w0     = 1 + strength_gain · sig
w(t)   = w0 · exp(−(t − t_ref) / τ)
```

Defaults put a flat, novel remark on a time constant of a couple of minutes and a strongly felt one on tens of minutes, capped at six hours. Those constants are session-scale on purpose. They are not a model of a human lifetime.

Recall rank is

```
score = cos(query, key) · w(t) · max(0.05, 1 + μ · cos(a_now, a_then))
```

Near-zero emotion vectors do not match or oppose anything. A hit above the cosine floor re-applies the stored feeling as a force, scaled by current strength, and restarts that trace's curve from where it still was (rehearsal). Traces under a fade line are marked faded and rank weakly. Under a lower floor they are dropped. The text is kept on a short forgotten list so the demo can show the loss.

A near-duplicate key rehearses the existing trace instead of storing a second copy.

## Subconscious

Emotion is not a module next to this stack. It is the pressure that weights the substrate, the bias on which pieces become futures, one of the filters, and half of the vector that is written back.

| Layer | What it does |
|---|---|
| Substrate | Memories, noise, and relationship links. All three persist across turns. A memory and a link store the emotion latent from the moment they were written, and both decay with the same salience curve, so a strongly felt link outlasts a flat one. |
| Futures | Several candidate thoughts, each a mix of substrate pieces. Emotional arousal raises the noise count and the amplitude of the mix. The noise is why a future is not just the nearest memory. A charge still builds, and when it reaches 1 a lower-ranked candidate is promoted and the charge has to rebuild. |
| Accuracy | Grounding. A lived memory scores high. Gaussian noise scores low. A noisy mix sits in between. This is the mix weight, not a judgment that the sentence is true. When anything grounded is present, pure noise is dropped. |
| Benefit | **Heuristic.** Cosine with the current hidden state: is this candidate about the turn in front of the model? On the phone, when MiniLM embedded the turn, that cosine is used instead. It is not a measured reward. |
| Risk | **Heuristic.** Opposition to the mood, or to the direction the feeling is moving. Ungrounded noise is marked a bit riskier. It is not a forecast of harm. |
| Affect | Cosine with the current emotion latent. Measured. This is the filter that breaks a tie toward the feeling. |
| Surfacing | The strongest one or two. If their scores are close, their vectors are blended and the blend is what steers. The pruned rows stay on the bubble trace so a person can see the churn. They are not put in the prompt. |

The gloss on a thought is the text of the pieces that formed it (a memory, a person's name, a token). It is not inner speech.

Person and idea labels are a **heuristic**: a closed list (friend, mother, …) plus a capitalized-word rule, and content words longer than four letters. Similarity between events is not part of that heuristic. It is the cosine of their keys. The code says so in `vitalis/relations.py`.

When the blend's parents are both memories, the midpoint is stored as an **imagined** trace with confidence below 1, and only up to a fraction of the pool. The store can tell it from a lived trace.

## The write

The life vector is one vector, not three knobs applied as three features:

```
life = α_e · tanh(||blend||) · blend/||blend||
     + α_s · salience · thought
     + α_m · tanh(mass) · (weighted recalled keys)
```

`α_e`, `α_s`, `α_m` only set the *direction*: how much of that direction is feeling, how much is the surfaced thought, how much is the memory that just came back. The defaults inside `VitalisConfig` are 3, 1, and 1.5. On a real host, `demo --model` and `chat` rescale them so the feeling's share matches 0.18 of the residual at full intensity, and the thought and the memory stay in that ratio. `--emotion-alpha` replaces the feeling's share.

That direction is what gets written. On a Transformers host the write is a gate on the **last** block, not a second copy of the old mid-block addition:

```
h ← h + gate · RMS(h) · RMSNorm(life + correction(early, mid))
```

`gate` is a scalar parameter, initialized at **0**. The correction is a linear map from the two reads, and its weight is initialized at **0**. With both at zero the hook returns the block output unchanged, so attaching the add-on does not move a single logit. `python -m vitalis gate` shows that on a random 4-block GPT-2, then takes gradient steps on `1 - cosine(last hidden, target)` with the language-model weights frozen. Only the gate and the correction move.

Two reads, both frozen buffers, no gradient:

- **Early block.** A Gaussian matrix, reduced by QR so its columns are orthonormal.
- **Mid block.** The same kind of map, aimed at the block the emotion basis was read from (layer 16 on Qwen2.5-1.5B). A `ModelAdapter` only chooses which index is early, mid, and last. The module is the same code at every hidden size. That is the portability. It is not a claim that a gate trained on one family works unchanged on another; that claim is not tested here.

`chat` and `demo --model` open the gate from 0 to **0.18**. Because the proposal is RMS-normalized, a gate of 0.18 makes the write's RMS 0.18 of the hidden state's own RMS. That is the same engineering fraction the previous mid-block coefficient used. It is not a weight trained on a corpus. `--gate 0` leaves the gate shut: the model answers, and the life does not move it. `--gate 0.1` sets the scalar yourself.

The planted mechanism demo has no residual stream. It still builds the same life vector and picks a fixed reply by cosine. The phone does the same with a logit bias. Both are labeled as stand-ins in the sections below.

The older hook, which adds a vector at one block with no gate, is still in `vitalis/steering.py`. The host uses it only when no write gate is attached. Tests check that path on a tiny random GPT-2. A Qwen completion quoted further down was produced by that mid-block addition in the December 16 build. The current real-model path writes at the last block through the gate, at the same 0.18 fraction. Those quoted strings are not re-measured here.

## Steering

The ungated hook is the fallback, used when no write gate is attached (the tests that build a tiny GPT-2, and any host that never calls `attach_writer`). It adds the life vector itself, not a unit direction scaled by a gate, to one block output. On the planted basis the residual RMS is `1/sqrt(d)`, so the default coefficient of 3 is a large push and the mechanism demo can show it. On a real model that same 3 is a couple of percent of one coordinate, which is why `chat` does not use this hook: it opens the gate instead. The fraction printed at extraction, `α / (residual_rms · sqrt(d))`, is still how to read an ungated coefficient. Above 1, the text usually falls apart.

The hook site is the block output. Hugging Face's `hidden_states[0]` is the embedding, and the last entry can include a final norm; a hook does not have that ambiguity.

The prompt is the conversation. Emotion words are not written into it. Pruned candidates are not written into it either.

Supported block layouts, detected automatically: GPT-2 / Bloom (`transformer.h`), Llama / Mistral / Qwen / Gemma / Phi (`model.layers`), GPT-NeoX / Pythia (`gpt_neox.layers`), OPT (`model.decoder.layers`). Anything else should implement the small host interface below rather than depend on the heuristic.

## Install

Python 3.10+. The core (pressure, memory, subconscious, the mechanism demo, the math tests) needs NumPy. Talking to a real model also needs PyTorch and Transformers.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[host,dev]"
pytest
python -m vitalis demo
```

`pytest` does not download a model. The hook tests build a tiny random GPT-2 from a config.

## Run

Mechanism demo, no download. The host places text in a planted latent space, which stands in for "the model's hidden state already carries affect and topic." Replies are chosen by cosine with `topic + δ` from a fixed set, so you can see the overlay move the spoken line. It is a measuring instrument, not a language model.

```bash
python -m vitalis demo
python -m vitalis gate
```

`gate` needs PyTorch and Transformers but no checkpoint. It prints the logit gap with the gate shut (zero) and the cosine after a few training steps.

A real causal LM. The first run extracts a basis and caches it under `~/.cache/vitalis` (override with `VITALIS_CACHE`). The next run only reads that file.

The recommended host is **Qwen2.5-1.5B-Instruct**. A basis for it ships in `bases/`, at layer 16, and is used automatically. SmolLM2-135M-Instruct remains the fast check when you want a download that fits in a minute; its probes do not separate, which is why it is not the default.

```bash
python -m vitalis demo --model Qwen/Qwen2.5-1.5B-Instruct
python -m vitalis chat --model Qwen/Qwen2.5-1.5B-Instruct
python -m vitalis extract --model HuggingFaceTB/SmolLM2-135M-Instruct
```

Chat commands: `/state`, `/dwell 30`, `/save path.npz`, `/quit`. Waiting between messages decays the field, because the chat loop follows the wall clock. `/dwell` advances engine time without a user turn, so the subconscious keeps sampling.

In Python, against a host you already loaded:

```python
from vitalis import Vitalis, VitalisConfig
from vitalis.extract import load_or_extract
from vitalis.hosts.transformers_host import load_transformers_host

host = load_transformers_host("HuggingFaceTB/SmolLM2-135M-Instruct", device="cpu")
basis, path = load_or_extract(host, host.layer)
engine = Vitalis(host, basis, VitalisConfig(emotion_alpha=2.5))
print(engine.respond("Hello.").reply)
engine.dwell(30)          # feelings decay, background thoughts run
engine.save_state("life.npz")
```

State files are not portable across bases. A basis belongs to one model and one layer.

### What the mechanism demo prints

These numbers are from `python -m vitalis demo` in this build.

Pressure, before any dialogue. Same kick on fear and on sadness:

```
t=0.4s   fear +0.73   sadness +0.14     fear onset is faster
t=2.0s   fear +0.93   sadness +0.51
t=24s    fear +0.31   sadness +0.62     sadness outlasts fear
joy at 1s   momentary +0.68   mood +0.01
|P| after one half-life (6s)   1.000 → 0.500
120° co-activation   joy +0.72  sadness +0.23  conflict 0.082
180° opposition      joy +0.52  sadness −0.20  conflict 0.000
```

Then a conversation. The death sentence is appraised as sadness, fear, and affection. The unsteered line only has the topic. The steered line follows the fast channel, which has already risen further than sadness. Mood is still near zero: it has not had time.

```
you › My closest friend died this morning.
appraisal  sadness +2.20, fear +1.70, affection +0.55
emotion    fear +0.98   sadness +0.63   affection +0.50
mood       fear +0.03   sadness +0.01
unsteered  You were talking about your friend.
vitalis ›  That's a shock. I'm a little afraid with you.
```

Twenty-four seconds of engine time later, fear has fallen (0.98 → 0.42) and sadness has not (0.63 → 0.79, still finishing its slow onset). Mood sadness is +0.24, behind the momentary state. Background thoughts keep returning to that memory; a few are marked surprise.

Five minutes later the spike has mostly settled. "I bought a box of paperclips" is appraised as calm +0.06 and answered with the paperclip line. Twelve minutes after that, the store is:

```
held       #2  strength 1.81   "My closest friend died this morning."
forgotten  "Hello."
           "I bought a box of paperclips."
```

The bench sentence is not a sadness prompt. The host's appraisal of it is calm +0.10. The death trace is the recall, the old fear and sadness are pushed back into the field, and the steered line changes again. The unsteered line is still just the topic.

```
you › I walked past the park bench we always sat on.
appraisal  calm +0.10
recalled   #2  the death, strength 1.80
emotion    fear +0.90   sadness +0.47    (both were ~0.1 before the recall)
unsteered  You were talking about your friend.
vitalis ›  That's a shock. I'm a little afraid with you.
```

On a real model the spoken line is sampled text, not a fixed reply. Pass `--model`. The same script prints a steered completion next to a greedy completion with `δ = 0`.

### A 135M model, in one run

`HuggingFaceTB/SmolLM2-135M-Instruct`, layer 18 of 30, hidden size 576, CPU. The basis file is 49,614 bytes and reloaded in 1.8 ms. Extraction had already been cached.

The nine probes are all positively aligned. Joy and sadness have cosine 0.71, sadness and fear 0.82, joy and affection 0.81. Nothing in this basis is opposed, so conflict stays at 0. A strong sentence lifts several channels together. That is the model's geometry, printed at extraction, not a circumplex the overlay imposed. Least-squares loads keep a mild sentence from pinning every channel to the ceiling: "Hello. How are you?" comes out affection +0.79, calm +0.71, joy +0.63 in the appraisal, and after 2.6 seconds the momentary state is curiosity +0.69, joy +0.67, affection +0.61, with mood still near zero.

The death sentence changes the greedy reply. No emotion word was added to the prompt.

```
unsteered  Oh no, that's so sad. Losing a friend can be a really tough experience.
steered    I'm so sorry to hear about your friend's loss.
```

The coefficient that produced that was 33.4, which is 0.18 of this model's residual RMS. The default planted coefficient of 3 would have been about 2% of one coordinate here, and would not have moved the text.

Three minutes of engine time later the spike has fallen back (intensity 0.17 on the next, affectively flat sentence). Eight minutes after the paperclips line, the store is:

```
held       the death, significance 5.29, strength 5.32
held       the greeting, significance 3.40, strength 4.38
forgotten  the paperclips
```

The bench sentence did not clear the recall threshold on this model. SmolLM2-135M is the fast check, not the host to trust for geometry.

### Qwen2.5-1.5B-Instruct, the recommended host

Layer 16 of 28, hidden size 1536, CPU, float32. The shipped file is `bases/Qwen_Qwen2.5-1.5B-Instruct-L16.npz` (128,022 bytes). `demo` and `chat` use layer 16 for this model instead of the generic 62% default, because a sweep of every block showed the useful separation here. A neutral contrast, at every layer tried, kept a minimum cosine of about +0.22: all nine directions shared an "emotional versus flat" axis. One-versus-rest is what the extractor uses now.

Cosine at layer 16, one-versus-rest (rows abbreviated to the pairs that matter):

```
joy–disgust      −0.41     joy–anger        −0.39
sadness–calm     −0.40     fear–affection   −0.39
joy–fear         −0.31     sadness–curiosity −0.28
calm–surprise    −0.22
```

Pushing joy and disgust together, the two most opposed directions, produces conflict 0.22. A 180° pair still cannot: nothing in this basis is a perfect opposite, and conflict only counts two channels that are both positive.

The death sentence is read as sadness +0.98, calm −0.98, fear +0.40, anger +0.39. Calm falling while sadness rises is the negative cosine, not a second label. Eight minutes later that trace is still strength 2.96 (significance 3.18). The paperclip trace is weaker (significance 1.45, strength 0.72) and has not yet fallen through the floor; on this model the reply was cheerful, so the encoding was not trivial. The mechanism demo, where paperclips are planted as nearly unemotional, is where the drop below the floor is obvious inside twelve minutes.

Centered hidden-state cosine, death versus the others: paperclips 0.29, "the bench we used to sit on" 0.35, "the park bench" 0.22. The recall floor is 0.30, so the bench we sat on is retrieved and the paperclips are not. After the feeling had gone back to rest (sadness −0.08, fear ~0), that recall moved the state to fear +0.66, anger +0.78, sadness +0.20, calm −0.66, and the greedy reply changed:

```
unsteered  It sounds like you had a normal day. Sometimes life is busy and mundane,
steered    It sounds like you're going through some tough emotions right now.
```

The prompt was the same. The difference is the vector added at layer 16. The death sentence itself, where the words already say someone died, only nudged an already-sympathetic reply ("can be an" versus "can be very"). The bench is the turn where the overlay, not the prompt, is doing the work.

## On a phone

Alan’s browser games live at `https://spectrallogic.github.io/…`. Vitalis has the same kind of page:

**https://spectrallogic.github.io/MagnumOpusVitalis/**

It is a single static site. Nothing is installed. The shell (the ring, the bars, the fading memories, the thought line) is a few kilobytes and paints immediately. The logit tables for both Qwen2.5 checkpoints ship in `site/public/bias/`. They share a vocabulary of 151,936 and do not share an embedding, so each checkpoint has its own table; the 0.5B q4 and q4f16 builds use the same 0.5B table. The worker asks for those files at the site root. A missing or unreadable table does not stop the model: the card still reaches Ready and the note says steering is unavailable. A card under the note checks the browser cache Transformers.js uses (`transformers-cache`) before touching the network. If the weight file is already there, the card says it is saved on this phone and is loading into memory. If it is not, the card says so and names the size of that file. While bytes move, the card shows the file name and, when the response has a Content-Length, megabytes done over the total and a percent. A missing length shows bytes so far and a moving bar, not a made-up percent. Clear saved model deletes that cache. The copy already in memory stays until the page is reloaded.

The words are sampled from a real instruct model running in the page, via transformers.js:

- **Qwen2.5-1.5B-Instruct, q4f16 on WebGPU**, when the browser reports a GPU and at least 8 GB of device memory. The file is about 1.2 GB. A recent Pixel 8 is in this group. If that session fails to start, the page loads the smaller model instead and says so.
- **Qwen2.5-0.5B-Instruct**, q4f16 on WebGPU or q4 on WASM when there is no WebGPU or the device reports under 8 GB. q4 is about 0.75 GB. This is the checkpoint a mid-range phone can actually finish loading.

The ONNX graph does not expose a decoder block's residual stream, so the page cannot run the write gate. The intervention that does run is a **logit bias**, and it is the phone's stand-in for that gate. The table is the checkpoint's tied word embeddings (the matrix shared with the output head, measured before quantization). One-versus-rest directions are bag-of-embeddings of the same probes the extractor uses. At each new token, the logit of every vocab item moves by how aligned that item's embedding is with one vector: the blend of momentary emotion and mood, plus the surfaced thought projected onto those same directions. The gain on the thought's share is 0.35 times its salience. That number is a heuristic scale, not a trained gate. The gain on the whole bias is clamped. The system prompt does not name an emotion and does not list the candidates that were pruned. The page says this in the note at the top. It is not activation addition, and it is not a canned line.

Under the ring, the phone draws the stack while it runs. Substrate counts (memories, links, noise, arousal), then each candidate with benefit, risk, accuracy, and affect, the pruned ones struck through and the one or two that surfaced left bright. Benefit and risk are marked as heuristics in the "How" note. Accuracy is the grounding weight. Affect is the cosine with the current feeling. Names of people and ideas come from the same word list as the Python substrate, and the page says so. The field above the stack is still the pressure: nine channels, each with its own onset, and the slower mood behind them.

What you said is read by MiniLM (q8, also on the device) projected onto those same probes, one versus the rest, and that vector is the force on the field. Recall uses the same MiniLM embedding, so a later sentence can bring a trace back. If MiniLM fails to start, the field falls back to the mean token cosine from the logit table and recall stays off; the page says which one happened. The ring's angles stay the Qwen2.5-1.5B layer-16 Gram matrix shipped in `recommended.json`.

Live voice uses the Web Speech API: Chrome on Android transcribes the mic (that recognizer is Google's, and it does leave the phone) and `speechSynthesis` speaks the reply with a voice already on the device. Turn-taking is automatic. A transcript that matches the line just spoken is ignored as echo. Tap Interrupt to cut the voice off; that path does not depend on the recognizer hearing you over the speaker. If the mic is blocked, or the browser has no recognizer, the page says so and the keyboard still works. There is no on-device Whisper model. The Web Speech path is the one Chrome on a Pixel actually implements well, and a second multi-hundred-megabyte download would fight the language model for memory.

A CPU run of the 0.5B q4 model (no WebGPU on the machine that produced it) is in `site/scripts/cpu-transcript.json`. The death sentence is read as sadness and fear, and the two greedy replies differ: "your friend's passing … support you and your friend" with the feeling held at zero, and "your loss … support you during this period" with the bias on. MiniLM's cosine between that sentence and "the park bench we always sat on" is 0.26, under the 0.30 recall floor, so the bench does not bring the death back. Qwen's own layer-16 state did, at 0.35. The phone's memory is a different embedder, and the page does not pretend otherwise.

GitHub Pages is already set to GitHub Actions on this repo. Merging to `master` runs `.github/workflows/pages.yml` and republishes the site. No new secret, token, or Pages setting is required. The phone does need a network the first time, because the weights come from Hugging Face, not from the git repository.

```bash
cd site
npm install
npm test
npm run dev
```

## Plug in a host

Any object with this surface works. `encode` returns one vector, width `hidden_size`, steering off. `generate` appends new text only. `spark_table` is optional; without it the sea has noise and memories and no token sparks. `encode_many` is optional and only used by extraction.

```python
class MyHost:
    model_id = "my-model"
    hidden_size = 2048
    num_layers = 24

    def encode(self, text: str):
        ...  # np.ndarray, shape (hidden_size,)

    def generate(self, messages: list[dict], steer, max_new_tokens: int) -> str:
        ...  # add `steer` at your chosen block while decoding, or ignore it

    def spark_table(self, n: int = 512, seed: int = 0):
        return None
```

`TransformersHost` is the built-in adapter. A new decoder family is a new entry in the block-path list in `vitalis/steering.py`, or a host that never calls that list. Extraction is `vitalis.extract.extract_basis(host)`. Cache keys include the model id, the layer, and a hash of the prompt catalog, so editing a prompt does not silently reuse an old file.

To point the basis at a different depth:

```bash
python -m vitalis extract --model <id> --layer 18 --rebuild-basis
```

For a host that does not already have a shipped basis, the default layer is about 62% of the way through the stack. Qwen2.5-1.5B-Instruct is the exception: its shipped basis is layer 16, and the launcher selects that layer for this model id. If a direction comes out near zero, the extractor refuses it rather than storing noise.

## Tests

```bash
pytest
```

The math tests check the closed forms, not loose ranges: pressure is exactly half after one half-life, onset and drop-off match `1 − exp(−t/τ)` and `exp(−t/τ)` while the drive is held still, mood tracks a constant feeling with its own `τ`, a 120° pair conflicts and a 180° pair does not, emotional traces outlast flat ones by the Ebbinghaus formula, rehearsal beats an unrehearsed twin, mood-congruent recall breaks a tie, the surprise charge opens and must rebuild, and a sad planted sentence produces a steering vector with a positive sadness component.

The layer tests check the add-on as one stack. A resonant memory still surfaces. A link to a person pulls the future off an orthogonal memory. Pure noise that happens to match the turn is dropped by accuracy when a memory is present. A candidate opposed to the mood is dropped by risk. Affect breaks a tie toward the current feeling. Higher arousal adds noise futures. Emotional pressure biases which memory is drawn. A strongly felt link is still there after a flat one has fallen through the floor. The friend mentioned in the death sentence is still in the graph on the next turn, and it survives a save and a load. At most two rows are marked surfaced.

The gate tests build the module at two hidden sizes. The early and mid matrices are orthonormal and frozen. With the gate at 0, a nonzero life vector leaves the hidden state and the logits unchanged. The open-gate formula matches `gate · RMS(h) · RMSNorm(direction)`. Six gradient steps on a random GPT-2, language-model weights frozen, move the gate and raise the cosine with the target. `python -m vitalis gate` prints the same demonstration.

The ungated hook test builds a 4-block random GPT-2 in memory and checks that the block output moves by exactly `δ` when no gate is attached. Nothing is downloaded.

## What was kept from the previous engine

The previous tree had two systems, `magnum_opus_v2` and `primordium`. This repository replaces both. A few pieces were carrying the idea and were rewritten into the overlay rather than abandoned:

- **Contrastive directions and a block-output hook.** Same intervention family as activation addition and contrastive activation addition. The hook still writes the block output, not `hidden_states`, for the indexing reason the old code had already found.
- **The layered subconscious, rebuilt in Alan's terms.** Substrate, futures, filters, surfacing. The surprise charge and the blend of the top two are still there. Emotion now runs through every layer, and relationship links sit in the substrate next to memories.
- **Memory as latent traces the subconscious samples**, with strength that decays, and a cap on imagined material in the pool.
- **More than one timescale.** The old limbic state kept fast, medium, and slow copies of each emotion. Here that is pressure, momentary emotion, and mood, because the request was specifically for pressure in vector space rather than three coupled ledgers.
- **An AR(1) reading of a lived series,** from primordium's `fit_dynamics`, restated as a time constant, and willing to say when a series is too flat to estimate.

Deliberately not carried over: the realtime thread, the face and the organism UI, neuromodulator names, the rule that the engine may only hold positive emotions, and false memories with no label. Negative channels are extracted and they steer. The host model's own alignment is untouched; this overlay does not remove it. Timescales are written down as parameters. The old project tried to fit a temperament and, failing that, used a flat one. A flat one hides the onset and decay the design is about. The geometry, which the model can actually supply, is the part that is measured.

## Limitations and next steps

- A single linear direction per name is a first-order sketch. Plenty of what a model does with emotion is not a direction you can add.
- The names are the probes we asked, in English, in one carrier sentence. They are not discovered atoms of affect, and they will not travel to a model that has barely seen that wording.
- Onset, decay, and the forgetting constants are chosen. They are easy to replace. They are not a fit to anyone's nervous system.
- One block, one coefficient. The right coefficient is empirical and should be checked per model, with a steered completion next to an unsteered one, before anyone trusts the tone. Too large a coefficient garbles the text. Too small a one does nothing visible.
- Memory is one vector and a string per exchange. There are no entities, no times, no "who said it."
- The subconscious gloss is the text of the pieces that survived, not a thought the model would endorse if you asked it.
- Benefit and risk are heuristics. Accuracy is a mix weight. Only affect, the pressure field, and the cosines are measurements of the host's geometry.
- Person and idea labels are a word list. A name the list does not contain is missed unless it is capitalized mid-sentence. Similarity links are cosines; those are measured.
- The write gate's 0.18 opening in `chat` is an engineering fraction, not a fit to a corpus. `fit_write_gate` and `python -m vitalis gate` are the training step, and they run on a tiny random model. A gate trained there is not a gate for Qwen.
- The phone cannot read or write a residual stream. Its logit bias is a stand-in, including the 0.35 scale on the surfaced thought. The bubbling on the page is the real stack, running on MiniLM embeddings and the shipped emotion geometry, not a recording.
- Imagined traces are blends. They are labeled. They can still be recalled, and a recalled blend re-evokes a diluted feeling. That is a creativity path and also a way to contaminate the store. The fraction cap is the only guard.
- Forgetting here is session-scale. A trace that matters at six hours is not a trace that matters at six months.
- Greedy decoding is the default so a difference between steered and unsteered text is the overlay's, not the sampler's.
- The mechanism demo's spoken lines (`python -m vitalis demo`, no `--model`) are a fixed set scored by cosine. They exist so the math is visible without a download. They are not evidence about a pretrained model. The phone page does not use them. Use `--model` for the Python hook, which adds the vector inside a decoder block. The phone adds a logit bias instead, because the ONNX graph has no residual stream to write to.

Worth doing next, in roughly this order: a held-out behavioral check that steering along an extracted direction moves completions in the probed direction more than a random direction of the same norm; per-model coefficient selection using the residual-RMS fraction already printed at extraction; more than one layer, only where a second layer earns it; letting `estimate_decay_tau` revise the channel clocks from a real session instead of the table in `channels.py`.

## Layout

```
vitalis/channels.py        onset, decay, valence priors
vitalis/basis.py           directions, cache file
vitalis/pressure.py        the field
vitalis/memory.py          significance and the forgetting curve
vitalis/relations.py       people, events, ideas, and the links
vitalis/subconscious.py    substrate, futures, filters, surfacing
vitalis/gate.py            frozen reads, zero-init write gate
vitalis/appraise.py        hidden state → force
vitalis/steering.py        the ungated hook, and where blocks live
vitalis/extract.py         one pass per host, then a file
vitalis/engine.py          one turn of the whole add-on
vitalis/hosts/             planted demo host, Transformers host
vitalis/demo.py            the scripted session
site/src/layers.ts         the same stack in the phone page
tests/                     math, layers, gate, hook, the demo's story
```

## References

The intervention is in the family of [Activation Addition](https://arxiv.org/abs/2308.10248) (Turner et al.) and [Contrastive Activation Addition](https://arxiv.org/abs/2312.06681) (Rimsky et al.), and the broader [representation engineering](https://arxiv.org/abs/2310.01405) program (Zou et al.). Anthropic has reported emotion-related features with causal effects on behavior in one of their models, and they are explicit that this does not settle subjective experience. That result is not a result about this repository's vectors. The forgetting curve is the elementary exponential form associated with Ebbinghaus: retention falls as `exp(−t/τ)`, and `τ` here grows with significance.
