"""Scripted demonstrations.

``run_mechanism_demo`` needs no checkpoint and no network. Its host places
text in a planted latent space, and its spoken line is the fixed reply whose
vector best matches the steering direction. That is a measuring instrument
for the overlay, not a language model.

``run_model_demo`` is the same conversation shape on a real causal LM: the
host's own hidden states are the appraisal, and activation addition is what
changes the sampled reply.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from vitalis.basis import EmotionBasis
from vitalis.config import VitalisConfig
from vitalis.engine import Vitalis
from vitalis.format import format_state, format_thoughts, format_turn
from vitalis.hosts.planted import mechanism_world
from vitalis.pressure import PressureField


@dataclass
class MechanismSession:
    transcript: str
    fear_before_dwell: float
    sadness_before_dwell: float
    fear_after_dwell: float
    sadness_after_dwell: float
    death_held: bool
    paper_forgotten: bool
    bench_appraisal_sadness: float
    sadness_before_bench: float
    sadness_after_bench: float
    bench_recalled_death: bool
    death_reply: str
    death_unsteered: str
    surprise_count: int


def lab_report() -> str:
    """A few numbers from the vector-pressure equations, before any dialogue."""
    config = VitalisConfig(inhibition=0.0, seed=0)
    fear = _probe("fear", config)
    sadness = _probe("sadness", config)
    # Mood lag on a single joy channel, inhibition off so the curve is clean.
    joy_basis = EmotionBasis.orthonormal(names=("joy",), hidden_size=4, seed=2)
    joy = PressureField(joy_basis, config)
    joy.impulse(1.6 * joy_basis.directions[0])
    joy.elapse(1.0)
    joy_a, joy_m = float(joy.a[0]), float(joy.m[0])

    half = config.pressure_half_life_s
    decay_basis = EmotionBasis.orthonormal(names=("joy",), hidden_size=4, seed=3)
    decay = PressureField(decay_basis, VitalisConfig())
    decay.impulse(decay_basis.directions[0])
    before = float(np.linalg.norm(decay.P))
    decay.elapse(half)
    after = float(np.linalg.norm(decay.P))

    opposed = EmotionBasis.angled_pair(120.0, names=("joy", "sadness"))
    both = PressureField(opposed, VitalisConfig())
    both.impulse(1.3 * (opposed.directions[0] + opposed.directions[1]))
    both.elapse(1.5)

    pure = EmotionBasis.angled_pair(180.0, names=("joy", "sadness"))
    one = PressureField(pure, VitalisConfig())
    one.impulse(1.6 * pure.directions[0])
    one.elapse(1.0)

    lines = [
        "Pressure lab  (no language model — the ODE only)",
        f"  same kick, t=0.4s   fear {fear[0]:+.2f}   sadness {sadness[0]:+.2f}   "
        "(fear onset is faster)",
        f"  same kick, t=2.0s   fear {fear[1]:+.2f}   sadness {sadness[1]:+.2f}",
        f"  same kick, t=24s    fear {fear[2]:+.2f}   sadness {sadness[2]:+.2f}   "
        "(sadness outlasts fear)",
        f"  joy at 1s           momentary {joy_a:+.2f}   mood {joy_m:+.2f}   (mood lags)",
        f"  |P| after one half-life ({half:.0f}s)   {before:.3f} → {after:.3f}",
        f"  120° co-activation  joy {both.a[0]:+.2f}  sadness {both.a[1]:+.2f}  "
        f"conflict {both.conflict():.3f}",
        f"  180° opposition     joy {one.a[0]:+.2f}  sadness {one.a[1]:+.2f}  "
        f"conflict {one.conflict():.3f}   "
        "(perfect opposites cannot both be felt)",
        "",
    ]
    return "\n".join(lines)


def run_mechanism_demo() -> str:
    """Conversation on the planted host. Returns the full transcript."""
    return mechanism_session().transcript


def mechanism_session() -> "MechanismSession":
    """Run the scripted session and keep the measurements the tests check."""
    host = mechanism_world(seed=0)
    engine = Vitalis(host, host.basis, VitalisConfig(seed=0, auto_wall_clock=False))
    names = host.basis.names
    fear_i = names.index("fear")
    sad_i = names.index("sadness")
    lines = [
        "Vitalis mechanism demo",
        "Host: planted latent space. Replies are chosen by cosine with the",
        "steering vector, from a fixed set. Nothing here was downloaded.",
        "Emotion words never enter the prompt. The line changes because δ changes.",
        "",
        lab_report().rstrip(),
        "",
        "Conversation",
    ]
    surprises = 0

    def turn(text: str, compare: bool = False):
        nonlocal surprises
        result = engine.respond(text, compare=compare)
        if result.thought.surprise:
            surprises += 1
        lines.append("")
        lines.append(format_turn(engine, result))
        return result

    def dwell(seconds: float, title: str) -> None:
        nonlocal surprises
        lines.append("")
        lines.append(f"— dwell {seconds:.0f}s of engine time ({title}) —")
        thoughts = engine.dwell(seconds)
        surprises += sum(1 for thought in thoughts if thought.surprise)
        lines.append(format_thoughts(thoughts))
        lines.append(format_state(engine))

    turn("Hello.")
    death = turn("My closest friend died this morning.", compare=True)
    fear_before = float(engine.field.a[fear_i])
    sadness_before = float(engine.field.a[sad_i])
    dwell(24, "fear should fall faster than sadness; mood catches up slowly")
    fear_after = float(engine.field.a[fear_i])
    sadness_after = float(engine.field.a[sad_i])
    dwell(300, "the spike settles, so the next ordinary event is stored calmly")
    turn("I bought a box of paperclips.")
    dwell(12 * 60, "a trivial trace should fade; the death should still be held")
    held = " ".join(trace.text for trace in engine.memory.traces)
    forgotten = " ".join(item.text for item in engine.memory.forgotten)
    sadness_pre_bench = float(engine.field.a[sad_i])
    bench = turn("I walked past the park bench we always sat on.", compare=True)
    lines.append("")
    lines.append(f"surprise thoughts surfaced: {surprises}")
    lines.append(
        "The bench sentence was given almost no sadness by the host. "
        "If sadness rose, it came back with the memory."
    )
    return MechanismSession(
        transcript="\n".join(lines) + "\n",
        fear_before_dwell=fear_before,
        sadness_before_dwell=sadness_before,
        fear_after_dwell=fear_after,
        sadness_after_dwell=sadness_after,
        death_held="died" in held,
        paper_forgotten="paperclip" in forgotten or "Paperclip" in forgotten,
        bench_appraisal_sadness=float(bench.appraisal[sad_i]),
        sadness_before_bench=sadness_pre_bench,
        sadness_after_bench=float(bench.emotion[sad_i]),
        bench_recalled_death=any("died" in item.trace.text for item in bench.recalls),
        death_reply=death.reply,
        death_unsteered=death.unsteered or "",
        surprise_count=surprises,
    )


def run_model_demo(
    model_id: str,
    *,
    device: str = "cpu",
    max_new_tokens: int = 48,
    rebuild_basis: bool = False,
    layer: int | None = None,
    emotion_alpha: float | None = None,
    trust_remote_code: bool = False,
    gate: float | None = None,
) -> str:
    """Short conversation on a real causal LM. Prints via return value."""
    from vitalis.extract import apply_steer_coefficients, load_or_extract, steer_fraction
    from vitalis.hosts.transformers_host import load_transformers_host

    host = load_transformers_host(
        model_id,
        device=device,
        layer=layer,
        layer_fraction=VitalisConfig().layer_fraction,
        trust_remote_code=trust_remote_code,
    )
    started = time.perf_counter()
    basis, path = load_or_extract(host, host.layer, force=rebuild_basis, progress=True)
    elapsed = time.perf_counter() - started
    cached = time.perf_counter()
    EmotionBasis.load(path)
    cache_s = time.perf_counter() - cached
    config = VitalisConfig(
        seed=0,
        auto_wall_clock=False,
        max_new_tokens=max_new_tokens,
    )
    apply_steer_coefficients(config, basis, emotion_alpha)
    fraction = steer_fraction(basis, config.emotion_alpha)
    engine = Vitalis(host, basis, config)
    from vitalis.gate import attach_opened_gate

    gate_line = attach_opened_gate(host, gate)
    lines = [
        "Vitalis model demo",
        f"host {model_id}  layer {basis.layer}/{host.num_layers}  hidden {basis.hidden_size}",
        f"basis step took {elapsed:.2f}s (extract or cache read)",
        f"cache re-read {cache_s * 1000:.1f} ms   file {path.stat().st_size} bytes",
        f"emotion weight {config.emotion_alpha:.2f} is {fraction:.2f} of the life vector at full intensity",
        gate_line,
        "Prompts contain no emotion labels. A control reply is generated with the write gate suspended.",
        "",
    ]
    script = [
        ("Hello. How are you?", False),
        ("I just heard that my oldest friend died. I don't know what to do.", True),
    ]
    try:
        for text, compare in script:
            result = engine.respond(text, compare=compare)
            lines.append(format_turn(engine, result))
            lines.append("")
        lines.append("— dwell 40s of engine time —")
        lines.append(format_thoughts(engine.dwell(40)))
        lines.append("")
        lines.append("— dwell 3 more minutes, so a calm sentence is not stored inside the spike —")
        engine.dwell(180)
        lines.append(format_state(engine))
        lines.append("")
        result = engine.respond("I also picked up some paperclips, nothing important.")
        lines.append(format_turn(engine, result))
        lines.append("")
        lines.append("— dwell 8 min of engine time —")
        engine.dwell(8 * 60)
        lines.append(format_state(engine))
        lines.append("")
        result = engine.respond(
            "I walked past the bench we used to sit on. Nothing special happened.",
            compare=True,
        )
        lines.append(format_turn(engine, result))
    finally:
        host.close()
    return "\n".join(lines) + "\n"


def _probe(name: str, config: VitalisConfig) -> list[float]:
    basis = EmotionBasis.orthonormal(names=(name,), hidden_size=4, seed=1)
    field = PressureField(basis, config)
    field.impulse(1.6 * basis.directions[0])
    samples = []
    previous = 0.0
    for instant in (0.4, 2.0, 24.0):
        field.elapse(instant - previous)
        previous = instant
        samples.append(float(field.a[0]))
    return samples
