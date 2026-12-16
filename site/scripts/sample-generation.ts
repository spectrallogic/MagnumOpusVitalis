/**
 * Headless check that a real Qwen2.5-0.5B-Instruct checkpoint produces the
 * reply, and that the logit bias changes it. This machine has no WebGPU, so
 * the run is the WASM/CPU build of the same ONNX file the phone uses when
 * WebGPU is missing. It does not prove the Pixel's GPU path.
 */
import { readFileSync, writeFileSync } from "node:fs";
import { LogitsProcessor, LogitsProcessorList, env, pipeline, type Tensor } from "@huggingface/transformers";
import { Life, type WorldPack } from "../src/engine.ts";
import { EMOTION_PROBES, NEUTRAL_PROBES, PROBE_NAMES, fitPrototypes, projectAppraisal, type Prototypes } from "../src/probes.ts";
import { applyLogitBias, parseBias, type BiasMeta, type BiasTable } from "../src/steer.ts";

env.allowLocalModels = false;
if (env.backends.onnx.wasm) env.backends.onnx.wasm.numThreads = 1;

const SYSTEM = "You are Vitalis. Reply in one or two short spoken sentences, in plain words.";
const STORY: { text: string; compare: boolean; gap: number }[] = [
  { text: "Hello.", compare: false, gap: 0 },
  { text: "My closest friend died this morning.", compare: true, gap: 24 },
  { text: "", compare: false, gap: 300 },
  { text: "I bought a box of paperclips.", compare: false, gap: 12 * 60 },
  { text: "I walked past the park bench we always sat on.", compare: true, gap: 0 },
];

class EmotionLogits extends LogitsProcessor {
  table: BiasTable;
  coeffs = new Float64Array(9);
  constructor(table: BiasTable) {
    super();
    this.table = table;
    this.coeffs = new Float64Array(table.names.length);
  }
  override _call(_ids: bigint[][], logits: Tensor): void {
    const view = logits as unknown as { data?: Float32Array; 0?: { data?: Float32Array } };
    const row = view[0]?.data ?? view.data;
    if (row) applyLogitBias(row, this.table, this.coeffs);
    return logits as unknown as void;
  }
}

function top(names: string[], values: ArrayLike<number>): string {
  return names
    .map((name, i) => ({ name, v: values[i] ?? 0 }))
    .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
    .slice(0, 3)
    .map((item) => `${item.name} ${item.v >= 0 ? "+" : ""}${item.v.toFixed(2)}`)
    .join(", ");
}

async function main(): Promise<void> {
  const meta = JSON.parse(readFileSync(new URL("../public/bias/qwen2.5-0.5b.json", import.meta.url), "utf8")) as BiasMeta;
  const table = parseBias(readFileSync(new URL("../public/bias/qwen2.5-0.5b.bin", import.meta.url)), meta.names);
  const pack = JSON.parse(readFileSync(new URL("../public/recommended.json", import.meta.url), "utf8")) as WorldPack;
  const life = new Life(pack, 1);
  const bias = new EmotionLogits(table);

  console.log("loading MiniLM…");
  const embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", { dtype: "q8", device: "cpu" });
  async function embed(text: string): Promise<number[]> {
    const out = await embedder(text, { pooling: "mean", normalize: true });
    return Array.from(out.data as Float32Array);
  }
  const neutral = [];
  for (const text of NEUTRAL_PROBES) neutral.push(await embed(text));
  const emotion = [];
  for (const name of PROBE_NAMES) {
    const rows = [];
    for (const text of EMOTION_PROBES[name]) rows.push(await embed(text));
    emotion.push(rows);
  }
  const prototypes: Prototypes = fitPrototypes([...PROBE_NAMES], emotion, neutral);
  console.log("prototype gain", prototypes.gain.toFixed(3));

  console.log("loading Qwen2.5-0.5B-Instruct q4…");
  const generator = await pipeline("text-generation", "onnx-community/Qwen2.5-0.5B-Instruct", {
    dtype: "q4",
    device: "cpu",
  });

  async function speak(messages: { role: string; content: string }[], coeffs: number[]): Promise<string> {
    bias.coeffs = Float64Array.from(coeffs);
    const list = new LogitsProcessorList();
    list.push(bias);
    const output = await generator(messages, {
      max_new_tokens: 32,
      do_sample: false,
      repetition_penalty: 1.05,
      logits_processor: list,
    });
    const generated = output[0]?.generated_text;
    if (Array.isArray(generated)) return String(generated[generated.length - 1]?.content ?? "").trim();
    return String(generated ?? "").trim();
  }

  const turns = [];
  for (const beat of STORY) {
    if (beat.gap) {
      life.pass(beat.gap);
      life.dwell(2);
      console.log(`elapsed ${beat.gap}s, now ${life.field.t.toFixed(0)}s`);
    }
    if (!beat.text) continue;
    const embedding = await embed(beat.text);
    const appraisal = projectAppraisal(embedding, prototypes);
    const opened = life.openTurn(beat.text, appraisal, Float64Array.from(embedding));
    const messages = [
      { role: "system", content: SYSTEM },
      ...life.messages.slice(-6),
      { role: "user", content: beat.text },
    ];
    console.log(`user: ${beat.text}`);
    console.log(`  appraisal ${top(prototypes.names, appraisal)}`);
    console.log(`  coeffs    ${top(pack.names, opened.coeffs)}`);
    let unsteered = "";
    if (beat.compare) {
      console.log("  sampling with the feeling held at zero…");
      unsteered = await speak(messages, opened.coeffs.map(() => 0) as unknown as number[]);
      console.log(`  zero: ${unsteered}`);
    }
    console.log("  sampling with the feeling…");
    const reply = await speak(messages, Array.from(opened.coeffs));
    console.log(`  steered: ${reply}`);
    const replyEmb = reply ? await embed(reply) : [];
    const turn = life.closeTurn(reply, Float64Array.from(replyEmb), unsteered);
    turns.push({
      user: beat.text,
      appraisal: top(prototypes.names, appraisal),
      coeffs: top(pack.names, opened.coeffs),
      emotion: top(pack.names, turn.emotion),
      recalls: turn.recalls.map((item) => ({
        cosine: Number(item.cosine.toFixed(3)),
        text: item.trace.text.split("\n")[0],
      })),
      thought: turn.thought.gloss,
      steered: reply,
      unsteered,
    });
  }

  const transcript = {
    model: "onnx-community/Qwen2.5-0.5B-Instruct",
    dtype: "q4",
    device: "cpu",
    mechanism: "unembedding logit bias from Qwen2.5-0.5B-Instruct tied embeddings; onset and memory from MiniLM",
    webgpu: false,
    turns,
  };
  const out = "/tmp/vitalis-transcript.json";
  writeFileSync(out, JSON.stringify(transcript, null, 2));
  console.log(`wrote ${out}`);
  await generator.dispose();
  await embedder.dispose();
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
