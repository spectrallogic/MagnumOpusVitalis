/**
 * Logit bias from a host checkpoint's own word embeddings.
 *
 * The phone's ONNX graph returns logits, not residual-stream states, so the
 * feeling cannot be added inside a decoder block. What it can do is shift the
 * distribution the model is about to sample. The table is the cosine of each
 * token with one-versus-rest directions in that checkpoint's tied embedding,
 * which is the same matrix as the output head before quantization.
 */

export const LOGIT_GAIN = 6;
const LOGIT_CLAMP = 8;

export interface BiasMeta {
  slug: string;
  model_id: string;
  onnx_id: string;
  names: string[];
  vocab: number;
  scale: number;
  appraisal_gain: number;
  neutral: number[];
  mechanism: string;
}

export interface BiasTable {
  names: string[];
  vocab: number;
  /** Multiply a stored int8 by this to recover the cosine. */
  scale: number;
  /** Row-major [vocab, names.length]. */
  data: Int8Array;
}

export function parseBias(input: ArrayBuffer | ArrayBufferView, names: string[]): BiasTable {
  const bytes = input instanceof ArrayBuffer ? new Uint8Array(input) : new Uint8Array(input.buffer, input.byteOffset, input.byteLength);
  const copy = bytes.slice();
  const view = new DataView(copy.buffer);
  const magic = String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3));
  if (magic !== "VBIA") throw new Error("This bias file is not a Vitalis table.");
  const version = view.getUint32(4, true);
  const vocab = view.getUint32(8, true);
  const k = view.getUint32(12, true);
  const scale = view.getFloat32(16, true);
  if (version !== 1) throw new Error(`Unknown bias table version ${version}.`);
  if (k !== names.length) throw new Error(`Bias table has ${k} emotions; the page expected ${names.length}.`);
  const count = vocab * k;
  if (copy.byteLength < 20 + count) throw new Error("Bias table is truncated.");
  return { names, vocab, scale, data: new Int8Array(copy.buffer, 20, count) };
}

/** Mean token cosine, minus the neutral carrier, times the shipped gain. */
export function appraiseTokens(ids: ArrayLike<number>, table: BiasTable, meta: BiasMeta): Float64Array {
  const k = table.names.length;
  const acc = new Float64Array(k);
  let n = 0;
  for (let i = 0; i < ids.length; i++) {
    const id = Number(ids[i]);
    if (!Number.isFinite(id) || id < 0 || id >= table.vocab) continue;
    n += 1;
    const row = id * k;
    for (let e = 0; e < k; e++) acc[e] += table.scale * table.data[row + e];
  }
  const z = new Float64Array(k);
  if (!n) return z;
  for (let e = 0; e < k; e++) {
    const centered = acc[e] / n - (meta.neutral[e] ?? 0);
    z[e] = centered * meta.appraisal_gain;
  }
  return z;
}

/**
 * Add the feeling to one row of logits. `coeffs` are the field's blend
 * (momentary emotion mixed with mood), one number per emotion, roughly in [-1, 1].
 * A positive sadness coefficient raises tokens whose embeddings point toward
 * sadness and lowers tokens that point the other way.
 */
export function applyLogitBias(
  logits: Float32Array,
  table: BiasTable,
  coeffs: ArrayLike<number>,
  gain = LOGIT_GAIN,
): void {
  const k = table.names.length;
  const vocab = Math.min(table.vocab, logits.length);
  const weights = new Float64Array(k);
  let any = false;
  for (let e = 0; e < k; e++) {
    const w = gain * (Number(coeffs[e]) || 0);
    weights[e] = w;
    if (Math.abs(w) > 1e-4) any = true;
  }
  if (!any) return;
  for (let t = 0; t < vocab; t++) {
    let delta = 0;
    const row = t * k;
    for (let e = 0; e < k; e++) {
      if (weights[e] === 0) continue;
      delta += weights[e] * table.scale * table.data[row + e];
    }
    if (delta > LOGIT_CLAMP) delta = LOGIT_CLAMP;
    else if (delta < -LOGIT_CLAMP) delta = -LOGIT_CLAMP;
    logits[t] += delta;
  }
}
