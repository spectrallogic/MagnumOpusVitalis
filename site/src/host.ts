import type { ModelEvent } from "./modelStatus";
import type { ChatTurn, HostOut } from "./protocol";

export interface ReadyModel {
  modelId: string;
  device: string;
  dtype: string;
  slug: string;
  embedder: boolean;
  steering: boolean;
}

interface Pending {
  resolve: (value: unknown) => void;
  reject: (error: Error) => void;
  onToken?: (text: string) => void;
}

/**
 * Talks to the model worker. The page stays responsive while weights download
 * and while tokens are sampled.
 */
export class Host {
  private worker: Worker;
  private pending = new Map<number, Pending>();
  private nextId = 1;
  onProgress: (label: string, ratio: number) => void = () => {};
  onModel: (event: ModelEvent) => void = () => {};
  onReady: (model: ReadyModel) => void = () => {};
  onError: (message: string) => void = () => {};

  constructor() {
    this.worker = new Worker(new URL("./llm.worker.ts", import.meta.url), { type: "module" });
    this.worker.onmessage = (ev: MessageEvent<HostOut>) => this.receive(ev.data);
    this.worker.onerror = (ev) => {
      this.onError(ev.message || "The model worker stopped.");
      this.failAll(new Error(ev.message || "The model worker stopped."));
    };
  }

  load(base: string, prefer: "large" | "small"): void {
    this.worker.postMessage({ type: "load", base, prefer });
  }

  sense(text: string): Promise<{ appraisal: number[]; embedding: number[] }> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve: (value) => resolve(value as { appraisal: number[]; embedding: number[] }), reject });
      this.worker.postMessage({ type: "sense", id, text });
    });
  }

  generate(messages: ChatTurn[], coeffs: number[], onToken?: (text: string) => void, maxNewTokens = 56): Promise<string> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve: (value) => resolve(String(value)), reject, onToken });
      this.worker.postMessage({ type: "generate", id, messages, coeffs, maxNewTokens });
    });
  }

  abort(): void {
    this.worker.postMessage({ type: "abort" });
  }

  private receive(message: HostOut): void {
    if (message.type === "model") {
      this.onModel(message.event);
      return;
    }
    if (message.type === "progress") {
      this.onProgress(message.label, message.ratio);
      return;
    }
    if (message.type === "ready") {
      this.onReady(message);
      return;
    }
    if (message.type === "error") {
      this.onError(message.message);
      this.failAll(new Error(message.message));
      return;
    }
    if (message.type === "token") {
      this.pending.get(message.id)?.onToken?.(message.text);
      return;
    }
    const waiter = this.pending.get(message.id);
    if (!waiter) return;
    this.pending.delete(message.id);
    if (message.type === "sense") waiter.resolve({ appraisal: message.appraisal, embedding: message.embedding });
    else if (message.type === "done") waiter.resolve(message.text);
  }

  private failAll(error: Error): void {
    for (const waiter of this.pending.values()) waiter.reject(error);
    this.pending.clear();
  }
}

export function preferredSize(): "large" | "small" {
  const gpu = typeof navigator !== "undefined" && "gpu" in navigator && !!(navigator as Navigator & { gpu?: unknown }).gpu;
  if (!gpu) return "small";
  const mem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  if (typeof mem === "number" && mem < 8) return "small";
  return "large";
}
