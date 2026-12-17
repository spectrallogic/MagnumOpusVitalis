/// <reference lib="webworker" />

import {
  AutoTokenizer,
  LogitsProcessor,
  LogitsProcessorList,
  TextStreamer,
  env,
  pipeline,
  type Tensor,
} from "@huggingface/transformers";
import type { HostIn, HostOut } from "./protocol";
import { EMOTION_PROBES, NEUTRAL_PROBES, PROBE_NAMES, fitPrototypes, projectAppraisal, type Prototypes } from "./probes";
import { appraiseTokens, applyLogitBias, parseBias, type BiasMeta, type BiasTable } from "./steer";
import { biasUrl, resolveSiteRoot } from "./biasLocate";
import { CACHE_NAME, WEIGHT_BYTES, cacheHasUrl, weightFile, weightUrl } from "./modelStatus";

env.allowLocalModels = false;
if (env.backends.onnx.wasm) env.backends.onnx.wasm.numThreads = 1;

const MODELS = {
  "qwen2.5-1.5b": {
    onnx: "onnx-community/Qwen2.5-1.5B-Instruct",
    label: "Qwen2.5-1.5B-Instruct",
  },
  "qwen2.5-0.5b": {
    onnx: "onnx-community/Qwen2.5-0.5B-Instruct",
    label: "Qwen2.5-0.5B-Instruct",
  },
} as const;

type Slug = keyof typeof MODELS;

class EmotionLogits extends LogitsProcessor {
  coeffs = new Float64Array(9);
  aborted = false;
  constructor(public table: BiasTable) {
    super();
    this.coeffs = new Float64Array(table.names.length);
  }
  override _call(_ids: bigint[][], logits: Tensor): void {
    if (this.aborted) throw new Error("aborted");
    const view = logits as unknown as { data?: Float32Array; 0?: { data?: Float32Array } };
    const row = view[0]?.data ?? view.data;
    if (row) applyLogitBias(row, this.table, this.coeffs);
    return logits as unknown as void;
  }
}

const scope = globalThis as unknown as {
  postMessage(message: HostOut): void;
  onmessage: ((ev: MessageEvent<HostIn>) => void) | null;
  navigator: Navigator & { gpu?: { requestAdapter(): Promise<unknown> } };
};

function post(message: HostOut): void {
  scope.postMessage(message);
}

let tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>> | null = null;
let generator: ((messages: unknown, opts: Record<string, unknown>) => Promise<unknown>) | null = null;
let embedder: ((text: string, opts: Record<string, unknown>) => Promise<{ data: Float32Array }>) | null = null;
let meta: BiasMeta | null = null;
let bias: EmotionLogits | null = null;
let prototypes: Prototypes | null = null;
let readySlug: Slug | null = null;
let cachedUrls: string[] = [];

async function snapshotCache(): Promise<void> {
  cachedUrls = [];
  try {
    if (typeof caches === "undefined" || !(await caches.has(CACHE_NAME))) return;
    const cache = await caches.open(CACHE_NAME);
    const keys = await cache.keys();
    cachedUrls = keys.map((request) => request.url);
  } catch {
    cachedUrls = [];
  }
}

function progress(label: string): (info: {
  status?: string;
  file?: string;
  name?: string;
  progress?: number;
  loaded?: number;
  total?: number;
}) => void {
  return (info) => {
    const file = info.file ?? "";
    const repo = typeof info.name === "string" ? info.name : "";
    const fromCache = !!(file && repo && cacheHasUrl(cachedUrls, weightUrl(repo, file.replace(/^\//, ""))));
    post({
      type: "model",
      event: {
        kind: "file",
        status: info.status ?? "",
        file: file || label,
        loaded: typeof info.loaded === "number" ? info.loaded : null,
        total: typeof info.total === "number" ? info.total : null,
        fromCache,
      },
    });
    // The thin bar still moves when the library reports a real fraction.
    if (info.status === "progress" && typeof info.progress === "number" && typeof info.total === "number" && typeof info.loaded === "number" && info.loaded < info.total) {
      const name = file ? file.split("/").pop() : label;
      post({ type: "progress", label: `${label} · ${name}`, ratio: Math.max(0, Math.min(1, info.loaded / info.total)) });
    }
  };
}

async function announceWeight(slug: Slug, dtype: "q4" | "q4f16"): Promise<void> {
  const spec = MODELS[slug];
  const file = weightFile(dtype);
  const url = weightUrl(spec.onnx, file);
  const fallback = slug === "qwen2.5-1.5b" ? WEIGHT_BYTES["qwen2.5-1.5b"].q4f16 : WEIGHT_BYTES["qwen2.5-0.5b"][dtype];
  let saved = false;
  let bytes: number | null = null;
  try {
    if (typeof caches !== "undefined" && (await caches.has(CACHE_NAME))) {
      const cache = await caches.open(CACHE_NAME);
      const hit = await cache.match(url);
      if (hit) {
        saved = true;
        const len = Number(hit.headers.get("content-length"));
        bytes = Number.isFinite(len) && len > 0 ? len : null;
      }
    }
  } catch {
    saved = false;
  }
  let approximate = false;
  if (!saved) {
    try {
      const head = await fetch(url, { method: "HEAD" });
      const len = Number(head.headers.get("content-length"));
      if (head.ok && Number.isFinite(len) && len > 0) {
        bytes = len;
      } else {
        bytes = fallback;
        approximate = true;
      }
    } catch {
      bytes = fallback;
      approximate = true;
    }
  }
  post({ type: "model", event: { kind: "cache", saved, bytes, approximate, label: spec.label } });
}

async function hasWebGPU(): Promise<boolean> {
  const gpu = scope.navigator?.gpu;
  if (!gpu) return false;
  try {
    return !!(await gpu.requestAdapter());
  } catch {
    return false;
  }
}

function siteRoot(base: string): string {
  const from = (globalThis as { location?: { href: string } }).location?.href || "https://localhost/";
  return resolveSiteRoot(base, from);
}

async function loadBias(base: string, slug: Slug): Promise<boolean> {
  const root = siteRoot(base);
  try {
    const metaRes = await fetch(biasUrl(root, slug, "json"));
    const binRes = await fetch(biasUrl(root, slug, "bin"));
    if (!metaRes.ok || !binRes.ok) {
      meta = null;
      bias = null;
      return false;
    }
    const parsed = (await metaRes.json()) as BiasMeta;
    const table = parseBias(await binRes.arrayBuffer(), parsed.names);
    if (table.vocab !== parsed.vocab) {
      meta = null;
      bias = null;
      return false;
    }
    meta = parsed;
    bias = new EmotionLogits(table);
    return true;
  } catch {
    meta = null;
    bias = null;
    return false;
  }
}

async function loadEmbedder(): Promise<boolean> {
  try {
    const pipe = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", {
      dtype: "q8",
      device: "wasm",
      progress_callback: progress("memory embedder"),
    });
    embedder = pipe as unknown as typeof embedder;
    try {
      const neutral = [];
      for (const text of NEUTRAL_PROBES) neutral.push(await embed(text));
      const emotion = [];
      for (const name of PROBE_NAMES) {
        const rows = [];
        for (const text of EMOTION_PROBES[name]) rows.push(await embed(text));
        emotion.push(rows);
      }
      const complete = neutral.every((row) => row.length > 0) && emotion.every((rows) => rows.every((row) => row.length > 0));
      prototypes = complete ? fitPrototypes([...PROBE_NAMES], emotion, neutral) : null;
    } catch {
      prototypes = null;
    }
    return true;
  } catch {
    embedder = null;
    prototypes = null;
    return false;
  }
}

async function loadGenerator(slug: Slug, gpu: boolean): Promise<{ device: string; dtype: string }> {
  const spec = MODELS[slug];
  tokenizer = await AutoTokenizer.from_pretrained(spec.onnx, { progress_callback: progress(spec.label) });
  const attempts: { device: "webgpu" | "wasm"; dtype: "q4f16" | "q4" }[] =
    slug === "qwen2.5-1.5b"
      ? [{ device: "webgpu", dtype: "q4f16" }]
      : gpu
        ? [
            { device: "webgpu", dtype: "q4f16" },
            { device: "wasm", dtype: "q4" },
          ]
        : [{ device: "wasm", dtype: "q4" }];
  let last: unknown = null;
  for (const attempt of attempts) {
    try {
      await announceWeight(slug, attempt.dtype);
      const pipe = await pipeline("text-generation", spec.onnx, {
        dtype: attempt.dtype,
        device: attempt.device,
        progress_callback: progress(spec.label),
      });
      generator = pipe as unknown as typeof generator;
      readySlug = slug;
      return attempt;
    } catch (error) {
      last = error;
      const message = error instanceof Error ? error.message : String(error);
      post({
        type: "model",
        event: { kind: "initializing", detail: `${spec.label} on ${attempt.device} did not start. ${message}` },
      });
    }
  }
  throw last instanceof Error ? last : new Error("The model did not start.");
}

function tokenIds(text: string): number[] {
  if (!tokenizer) return [];
  const encoded = tokenizer(text, { add_special_tokens: false }) as { input_ids?: { data?: ArrayLike<number | bigint> } };
  const data = encoded.input_ids?.data;
  if (!data) return [];
  return Array.from(data, (id) => Number(id));
}

async function embed(text: string): Promise<number[]> {
  if (!embedder || !text.trim()) return [];
  const out = await embedder(text, { pooling: "mean", normalize: true });
  return Array.from(out.data);
}

function replyText(output: unknown, streamed: string): string {
  if (streamed.trim()) return streamed.trim();
  const row = Array.isArray(output) ? output[0] : null;
  const generated = row && typeof row === "object" ? (row as { generated_text?: unknown }).generated_text : null;
  if (Array.isArray(generated)) {
    const last = generated[generated.length - 1] as { content?: string } | undefined;
    return (last?.content ?? "").trim();
  }
  if (typeof generated === "string") return generated.trim();
  return "";
}

let chain: Promise<void> = Promise.resolve();
function later(job: () => Promise<void>): void {
  chain = chain.then(job, job);
}

async function boot(base: string, prefer: "large" | "small"): Promise<void> {
  post({ type: "model", event: { kind: "checking" } });
  await snapshotCache();
  const gpu = await hasWebGPU();
  let slug: Slug = prefer === "large" && gpu ? "qwen2.5-1.5b" : "qwen2.5-0.5b";
  await announceWeight(slug, slug === "qwen2.5-1.5b" || gpu ? "q4f16" : "q4");
  const embedderOk = await loadEmbedder();
  let device = "wasm";
  let dtype = "q4";
  let steering = await loadBias(base, slug);
  try {
    ({ device, dtype } = await loadGenerator(slug, gpu));
  } catch (error) {
    if (slug === "qwen2.5-0.5b") throw error;
    post({
      type: "model",
      event: {
        kind: "initializing",
        detail: "1.5B did not start. Checking the smaller Qwen2.5-0.5B-Instruct instead.",
      },
    });
    slug = "qwen2.5-0.5b";
    steering = await loadBias(base, slug);
    ({ device, dtype } = await loadGenerator(slug, gpu));
  }
  post({
    type: "ready",
    modelId: MODELS[slug].label,
    device,
    dtype,
    slug,
    embedder: embedderOk,
    steering,
  });
}

async function generate(id: number, messages: unknown, coeffs: number[], maxNewTokens: number): Promise<void> {
  if (!generator || !tokenizer) throw new Error("The model is not loaded yet.");
  const list = new LogitsProcessorList();
  if (bias) {
    bias.aborted = false;
    bias.coeffs = Float64Array.from(coeffs);
    list.push(bias);
  }
  let streamed = "";
  const streamer = new TextStreamer(tokenizer, {
    skip_prompt: true,
    skip_special_tokens: true,
    callback_function: (token: string) => {
      streamed += token;
      post({ type: "token", id, text: streamed });
    },
  });
  try {
    const output = await generator(messages, {
      max_new_tokens: maxNewTokens,
      do_sample: false,
      repetition_penalty: 1.05,
      logits_processor: list,
      streamer,
    });
    post({ type: "done", id, text: replyText(output, streamed) });
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    if ((bias && bias.aborted) || /aborted/i.test(message)) {
      post({ type: "done", id, text: streamed.trim() });
      return;
    }
    throw error;
  }
}

scope.onmessage = (ev) => {
  const message = ev.data;
  if (message.type === "abort") {
    if (bias) bias.aborted = true;
    return;
  }
  later(async () => {
    try {
      if (message.type === "load") {
        await boot(message.base, message.prefer);
        return;
      }
      if (message.type === "sense") {
        if (!tokenizer) throw new Error("The model is not loaded yet.");
        const embedding = await embed(message.text);
        const appraisal =
          prototypes && embedding.length
            ? Array.from(projectAppraisal(embedding, prototypes))
            : bias && meta
              ? Array.from(appraiseTokens(tokenIds(message.text), bias.table, meta))
              : [0, 0, 0, 0, 0, 0, 0, 0, 0];
        post({ type: "sense", id: message.id, appraisal, embedding });
        return;
      }
      if (message.type === "generate") {
        await generate(message.id, message.messages, message.coeffs, message.maxNewTokens);
      }
    } catch (error) {
      post({ type: "error", message: error instanceof Error ? error.message : String(error) });
    }
  });
};
