import assert from "node:assert/strict";
import { test } from "node:test";
import {
  WEIGHT_BYTES,
  cacheHasUrl,
  formatBytes,
  initialView,
  knownTotal,
  reduceStatus,
  weightFile,
  weightUrl,
  type ModelView,
} from "./modelStatus.ts";

test("a cache hit is the exact weight URL and nothing else", () => {
  const url = weightUrl("onnx-community/Qwen2.5-0.5B-Instruct", weightFile("q4"));
  const keys = [
    "https://huggingface.co/Xenova/all-MiniLM-L6-v2/resolve/main/onnx/model_quantized.onnx",
    url,
  ];
  assert.equal(cacheHasUrl(keys, url), true);
  assert.equal(cacheHasUrl(keys, weightUrl("onnx-community/Qwen2.5-1.5B-Instruct", weightFile("q4f16"))), false);
  assert.equal(cacheHasUrl([`${url}?download=1`], url), true);
});

test("the fallback sizes are the measured content lengths", () => {
  assert.equal(formatBytes(WEIGHT_BYTES["qwen2.5-0.5b"].q4), "750 MB");
  assert.equal(formatBytes(WEIGHT_BYTES["qwen2.5-0.5b"].q4f16), "461 MB");
  assert.equal(formatBytes(WEIGHT_BYTES["qwen2.5-1.5b"].q4f16), "1.14 GB");
  assert.equal(formatBytes(WEIGHT_BYTES.embedder), "21.9 MB");
});

test("a missing weight says it is not on the phone, with the real size", () => {
  const view = reduceStatus(initialView(), {
    kind: "cache",
    saved: false,
    bytes: WEIGHT_BYTES["qwen2.5-1.5b"].q4f16,
    approximate: false,
    label: "Qwen2.5-1.5B-Instruct",
  });
  assert.equal(view.phase, "downloading");
  assert.equal(view.title, "Not on this phone yet");
  assert.match(view.body, /Downloading Qwen2\.5-1\.5B-Instruct \(1\.14 GB, one time only\)/);
  assert.equal(view.percent, null);
  assert.equal(view.indeterminate, true);
});

test("a saved weight says it is loading into memory", () => {
  const view = reduceStatus(initialView(), {
    kind: "cache",
    saved: true,
    bytes: WEIGHT_BYTES["qwen2.5-0.5b"].q4,
    approximate: false,
    label: "Qwen2.5-0.5B-Instruct",
  });
  assert.equal(view.phase, "loading-cache");
  assert.equal(view.title, "Saved on this phone");
  assert.match(view.body, /Loading Qwen2\.5-0\.5B-Instruct into memory \(750 MB\)/);
});

test("an approximate size is labeled as approximate", () => {
  const view = reduceStatus(initialView(), {
    kind: "cache",
    saved: false,
    bytes: 786_156_820,
    approximate: true,
    label: "Qwen2.5-0.5B-Instruct",
  });
  assert.match(view.body, /about 750 MB/);
});

test("a real content length shows percent and bytes over total", () => {
  let view = reduceStatus(initialView(), {
    kind: "cache",
    saved: false,
    bytes: 800,
    approximate: false,
    label: "Qwen",
  });
  const chunks = new Map();
  view = reduceStatus(
    view,
    { kind: "file", status: "progress", file: "onnx/model_q4.onnx", loaded: 200 * 1024 * 1024, total: 800 * 1024 * 1024, fromCache: false },
    chunks,
  );
  assert.equal(view.phase, "downloading");
  assert.equal(view.percent, 25);
  assert.match(view.fileLine, /model_q4\.onnx · 200 MB \/ 800 MB · 25%/);
  assert.equal(view.indeterminate, false);
});

test("a total that grows with the bytes is not shown as a percent", () => {
  const chunks = new Map();
  let view: ModelView = initialView();
  view = reduceStatus(
    view,
    { kind: "file", status: "progress", file: "onnx/model_q4.onnx", loaded: 65_536, total: 65_536, fromCache: false },
    chunks,
  );
  assert.equal(view.percent, null);
  assert.match(view.fileLine, /so far/);
  assert.equal(view.indeterminate, true);
  view = reduceStatus(
    view,
    { kind: "file", status: "progress", file: "onnx/model_q4.onnx", loaded: 131_072, total: 131_072, fromCache: false },
    chunks,
  );
  assert.equal(view.percent, null);
  assert.match(view.fileLine, /so far/);
  assert.equal(knownTotal({ loaded: 65_536, reportedTotal: 65_536, known: false }, 131_072, 131_072).known, false);
});

test("the last chunk of a known length can reach 100 percent", () => {
  const chunks = new Map();
  let view = reduceStatus(
    initialView(),
    { kind: "file", status: "progress", file: "onnx/model_q4.onnx", loaded: 50, total: 100, fromCache: true },
    chunks,
  );
  view = reduceStatus(
    view,
    { kind: "file", status: "progress", file: "onnx/model_q4.onnx", loaded: 100, total: 100, fromCache: true },
    chunks,
  );
  assert.equal(view.phase, "loading-cache");
  assert.equal(view.percent, 100);
});

test("a finished weight file moves to starting, and an error keeps its message", () => {
  const started = reduceStatus(initialView(), {
    kind: "file",
    status: "done",
    file: "onnx/model_q4f16.onnx",
    loaded: null,
    total: null,
    fromCache: true,
  });
  assert.equal(started.phase, "initializing");
  assert.match(started.body, /Getting it ready to answer|Weights are read/);
  const failed = reduceStatus(started, { kind: "error", message: "The model did not start." });
  assert.equal(failed.phase, "error");
  assert.equal(failed.body, "The model did not start.");
  assert.equal(failed.showBar, false);
});

test("the memory embedder does not replace the language-model verdict", () => {
  let view = reduceStatus(initialView(), {
    kind: "cache",
    saved: false,
    bytes: WEIGHT_BYTES["qwen2.5-1.5b"].q4f16,
    approximate: false,
    label: "Qwen2.5-1.5B-Instruct",
  });
  view = reduceStatus(view, {
    kind: "file",
    status: "download",
    file: "onnx/model_quantized.onnx",
    loaded: null,
    total: null,
    fromCache: false,
  });
  assert.equal(view.title, "Not on this phone yet");
  assert.match(view.body, /1\.14 GB, one time only/);
  assert.match(view.fileLine, /model_quantized\.onnx/);
});

test("a small file does not replace the weight file on screen", () => {
  const chunks = new Map();
  let view = reduceStatus(
    initialView(),
    { kind: "file", status: "progress", file: "onnx/model_q4.onnx", loaded: 10, total: 100, fromCache: false },
    chunks,
  );
  view = reduceStatus(
    view,
    { kind: "file", status: "progress", file: "tokenizer.json", loaded: 5, total: 10, fromCache: false },
    chunks,
  );
  assert.match(view.fileLine, /model_q4\.onnx/);
});
