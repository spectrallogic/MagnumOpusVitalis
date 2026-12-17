/**
 * Honest model-load status for the phone page.
 *
 * Transformers.js stores files in the Cache Storage bucket `transformers-cache`.
 * A hit on the weight file means the bytes are already on this phone. A miss
 * means they are not. Progress events carry `loaded` and `total` from the
 * response. `total` is a real Content-Length only when it stays larger than
 * `loaded` while the file is still arriving. When the library has no length,
 * it sets `total` equal to `loaded` and the percent stays at 100; that number
 * is not shown.
 *
 * The byte counts in `WEIGHT_BYTES` are the Content-Length values of those
 * files on huggingface.co, measured 2026-12-17. They are a fallback for the
 * sentence shown before a download, used only when a HEAD request does not
 * return a length. The UI marks that fallback as approximate.
 */

export const CACHE_NAME = "transformers-cache";

export const WEIGHT_BYTES = {
  "qwen2.5-1.5b": { q4f16: 1_221_878_940 },
  "qwen2.5-0.5b": { q4f16: 483_003_582, q4: 786_156_820 },
  embedder: 22_972_370,
} as const;

export type Phase = "checking" | "downloading" | "loading-cache" | "initializing" | "ready" | "error";

export interface ModelView {
  phase: Phase;
  title: string;
  body: string;
  fileLine: string;
  file: string;
  percent: number | null;
  showBar: boolean;
  indeterminate: boolean;
  retry: boolean;
}

export type ModelEvent =
  | { kind: "checking" }
  | { kind: "cache"; saved: boolean; bytes: number | null; approximate: boolean; label: string }
  | {
      kind: "file";
      status: string;
      file: string;
      loaded: number | null;
      total: number | null;
      fromCache: boolean;
    }
  | { kind: "initializing"; detail: string }
  | { kind: "ready"; label: string; device: string; dtype: string; steering?: boolean }
  | { kind: "error"; message: string }
  | { kind: "cleared"; removed: boolean };

export function weightUrl(repo: string, file: string): string {
  return `https://huggingface.co/${repo}/resolve/main/${file}`;
}

export function weightFile(dtype: "q4" | "q4f16"): string {
  return `onnx/model_${dtype}.onnx`;
}

/** True when one of the cache keys is this exact Hugging Face URL. */
export function cacheHasUrl(keys: readonly string[], url: string): boolean {
  return keys.some((key) => key === url || key.startsWith(`${url}?`));
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "";
  const mb = bytes / (1024 * 1024);
  if (mb < 0.1) {
    const kb = bytes / 1024;
    return `${kb < 10 ? kb.toFixed(1) : Math.round(kb)} KB`;
  }
  if (mb < 1024) {
    const rounded = mb >= 100 ? Math.round(mb) : Math.round(mb * 10) / 10;
    return `${rounded.toLocaleString("en-US")} MB`;
  }
  return `${(mb / 1024).toFixed(2)} GB`;
}

export function initialView(): ModelView {
  return {
    phase: "checking",
    title: "Checking this phone",
    body: "Looking for a saved copy of the model.",
    fileLine: "",
    file: "",
    percent: null,
    showBar: true,
    indeterminate: true,
    retry: false,
  };
}

interface Chunk {
  loaded: number;
  reportedTotal: number;
  known: boolean;
}

/**
 * A Content-Length is real when bytes still remain (`loaded < total`), or
 * when an earlier chunk of the same file already established that length.
 * A total that grows in lockstep with `loaded` is the library's fallback
 * for a missing length, and it is not a percent.
 */
export function knownTotal(prev: Chunk | undefined, loaded: number, total: number): { known: boolean; total: number | null } {
  if (!Number.isFinite(loaded) || !Number.isFinite(total) || total <= 0 || loaded < 0) {
    return { known: false, total: null };
  }
  if (loaded < total) return { known: true, total };
  if (prev?.known && prev.reportedTotal === total) return { known: true, total };
  if (prev && prev.loaded < loaded && prev.loaded === prev.reportedTotal) return { known: false, total: null };
  return { known: false, total: null };
}

export function reduceStatus(view: ModelView, event: ModelEvent, chunks: Map<string, Chunk> = new Map()): ModelView {
  if (event.kind === "checking") return initialView();
  if (event.kind === "error") {
    return {
      phase: "error",
      title: "The model did not start",
      body: event.message || "Something stopped the load.",
      fileLine: "",
      file: view.file,
      percent: null,
      showBar: false,
      indeterminate: false,
      retry: true,
    };
  }
  if (event.kind === "cleared") {
    return {
      phase: "checking",
      title: event.removed ? "Saved model cleared" : "Nothing was saved",
      body: event.removed
        ? "The copy in memory stays until you reload this page. Tap Retry to download the files again."
        : "This phone had no saved model files.",
      fileLine: "",
      file: "",
      percent: null,
      showBar: false,
      indeterminate: false,
      retry: event.removed,
    };
  }
  if (event.kind === "cache") {
    const size = event.bytes != null && event.bytes > 0 ? formatBytes(event.bytes) : "";
    if (event.saved) {
      const howMuch = size ? ` (${size})` : "";
      return {
        phase: "loading-cache",
        title: "Saved on this phone",
        body: `Loading ${event.label} into memory${howMuch}.`,
        fileLine: "",
        file: "",
        percent: null,
        showBar: true,
        indeterminate: true,
        retry: false,
      };
    }
    const amount = size ? (event.approximate ? `about ${size}` : size) : "the weights";
    return {
      phase: "downloading",
      title: "Not on this phone yet",
      body: `Downloading ${event.label} (${amount}, one time only).`,
      fileLine: "",
      file: "",
      percent: null,
      showBar: true,
      indeterminate: true,
      retry: false,
    };
  }
  if (event.kind === "initializing") {
    return {
      ...view,
      phase: "initializing",
      title: "Starting the model",
      body: event.detail,
      fileLine: "",
      percent: null,
      showBar: true,
      indeterminate: true,
      retry: false,
    };
  }
  if (event.kind === "ready") {
    return {
      phase: "ready",
      title: "Ready",
      body: `${event.label} · ${event.device} · ${event.dtype}${event.steering === false ? " · steering unavailable" : ""}`,
      fileLine: "",
      file: "",
      percent: 100,
      showBar: false,
      indeterminate: false,
      retry: false,
    };
  }
  return applyFile(view, event, chunks);
}

function isLanguageWeight(file: string): boolean {
  return /model_q4(f16)?\.onnx$/.test(file);
}

function applyFile(view: ModelView, event: Extract<ModelEvent, { kind: "file" }>, chunks: Map<string, Chunk>): ModelView {
  const file = event.file || "weights";
  if (view.phase === "ready" || view.phase === "error") return view;
  if (isLanguageWeight(view.file) && !isLanguageWeight(file) && event.status !== "ready") return view;

  const weight = isLanguageWeight(file);
  const phase: Phase = weight ? (event.fromCache ? "loading-cache" : "downloading") : view.phase;
  const title = weight ? (event.fromCache ? "Saved on this phone" : "Not on this phone yet") : view.title;

  if (event.status === "done" && weight) {
    chunks.delete(file);
    return {
      phase: "initializing",
      title: "Starting the model",
      body: "Weights are read. Getting it ready to answer.",
      fileLine: fileName(file),
      file,
      percent: null,
      showBar: true,
      indeterminate: true,
      retry: false,
    };
  }
  if (event.status === "ready") {
    if (!isLanguageWeight(view.file)) return view;
    return {
      ...view,
      phase: "initializing",
      title: "Starting the model",
      body: "Weights are read. Getting it ready to answer.",
      percent: null,
      showBar: true,
      indeterminate: true,
      retry: false,
    };
  }

  let percent: number | null = null;
  let fileLine = fileName(file);
  let indeterminate = true;
  if (event.status === "progress" && event.loaded != null && event.total != null) {
    const prev = chunks.get(file);
    const judged = knownTotal(prev, event.loaded, event.total);
    chunks.set(file, { loaded: event.loaded, reportedTotal: event.total, known: judged.known });
    if (judged.known && judged.total) {
      percent = Math.max(0, Math.min(100, Math.round((event.loaded / judged.total) * 100)));
      fileLine = `${fileName(file)} · ${formatBytes(event.loaded)} / ${formatBytes(judged.total)} · ${percent}%`;
      indeterminate = false;
    } else {
      fileLine = `${fileName(file)} · ${formatBytes(event.loaded)} so far`;
    }
  } else if (event.status === "initiate" || event.status === "download") {
    fileLine = fileName(file);
  }

  return {
    phase,
    title,
    body: weight
      ? event.fromCache
        ? "Reading a saved file into memory."
        : "Downloading a file that is not saved on this phone yet."
      : view.body,
    fileLine,
    file,
    percent,
    showBar: true,
    indeterminate,
    retry: false,
  };
}

function fileName(file: string): string {
  const parts = file.split("/");
  return parts[parts.length - 1] || file;
}
