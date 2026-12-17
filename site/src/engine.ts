/**
 * The Vitalis overlay, in the browser.
 *
 * Same equations as the Python package: pressure dissipates, channels track it
 * with separate onset and decay, mood lags, memory follows an exponential
 * forgetting curve, and one layered subconscious: substrate, futures,
 * filters (benefit, risk, accuracy, affect), then one or two surfaced thoughts.
 *
 * `respond` still has the old planted mouth: a fixed line scored by cosine.
 * The phone does not call it. `openTurn` / `closeTurn` take an appraisal and a
 * semantic vector measured on a real model, and the coefficients they return
 * are added to that model's logits. The words are not chosen here.
 */

import { RelationBook, buildFutures, filterFutures, type Bubble, type Piece } from "./layers.ts";

export type { Bubble } from "./layers.ts";

export interface Rule {
  needle: string;
  weights: Record<string, number>;
  topic: string;
}

export interface Reply {
  text: string;
  vector: number[];
}

export interface WorldPack {
  kind: string;
  model_id: string;
  layer: number;
  hidden_size: number;
  names: string[];
  onset: number[];
  decay: number[];
  valence_prior: number[];
  gram: number[][];
  directions: number[];
  projection_scale: number[];
  baseline: number[];
  residual_rms: number;
  valence: number[] | null;
  topics: Record<string, number[]>;
  rules: Rule[];
  replies: Reply[];
  sparks: { labels: string[]; vectors: number[] };
  mouth: string;
  min_off_diagonal?: number;
}

export interface Trace {
  id: number;
  text: string;
  key: Float64Array;
  emotion: Float64Array;
  emotionLatent: Float64Array;
  arousal: number;
  valence: number;
  novelty: number;
  relevance: number;
  significance: number;
  strength0: number;
  tau: number;
  tRef: number;
  rehearsals: number;
  source: "lived" | "imagined";
  confidence: number;
  faded: boolean;
}

export interface Recall {
  trace: Trace;
  score: number;
  cosine: number;
  strength: number;
}

export interface Thought {
  vector: Float64Array;
  source: string;
  gloss: string;
  salience: number;
  surprise: boolean;
  blended: boolean;
}

export interface Turn {
  user: string;
  reply: string;
  unsteered: string;
  appraisal: Float64Array;
  emotion: Float64Array;
  mood: Float64Array;
  conflict: number;
  intensity: number;
  valence: number;
  recalls: Recall[];
  thought: Thought;
  steeringNorm: number;
  time: number;
}

const CFG = {
  halfLife: 6,
  beta: 1.25,
  inhibition: 0.55,
  moodTau: 75,
  moodWeight: 0.35,
  substep: 0.05,
  appraisalGain: 1.35,
  emotionAlpha: 3,
  subAlpha: 1,
  memAlpha: 1.5,
  settle: 2.6,
  reevokeSettle: 2.2,
  arousalW: 1.7,
  noveltyW: 0.28,
  valenceW: 0.22,
  relevanceW: 0.3,
  rehearsalW: 0.18,
  tauMin: 80,
  tauGrowth: 1.15,
  tauMax: 6 * 3600,
  strengthGain: 0.85,
  fade: 0.22,
  forget: 0.07,
  rehearsalBoost: 0.4,
  consolidate: 0.985,
  maxImagined: 0.25,
  imaginedConf: 0.45,
  imaginedScale: 0.55,
  moodCongruent: 0.65,
  minCosine: 0.3,
  recallK: 3,
  reevoke: 1.05,
  seaNoise: 5,
  seaMemory: 4,
  seaSparks: 3,
  sparkPool: 16,
  l1: 8,
  l2: 3,
  surpriseRate: 0.2,
  surpriseJitter: 0.25,
  conflictSurprise: 0.8,
  sampleBias: 1.4,
  noiseBias: 0.35,
  sampleTemp: 4,
  blendMargin: 0.2,
  thoughtForce: 0.1,
  noiseFromArousal: 3,
  futureNoise: 0.55,
  thoughtChannel: 0.35,
  dwellStep: 2,
};

export function zeros(n: number): Float64Array {
  return new Float64Array(n);
}

export function clone(v: Float64Array): Float64Array {
  return new Float64Array(v);
}

export function norm(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

export function unit(v: ArrayLike<number>): Float64Array {
  const n = norm(v);
  const out = new Float64Array(v.length);
  if (n < 1e-8) return out;
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

export function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

function softmax(scores: number[], temperature: number): number[] {
  const z = scores.map((s) => s * temperature);
  const m = Math.max(...z);
  const e = z.map((v) => Math.exp(v - m));
  const t = e.reduce((a, b) => a + b, 0);
  return e.map((v) => v / t);
}

/** Seeded RNG with the same interface the subconscious needs. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rng: () => number): number {
  const u = Math.max(1e-12, rng());
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

/** Solve G u = rhs for a small dense Gram matrix. Ridge keeps a near-copy pair invertible. */
export function solveGram(gram: number[][], rhs: Float64Array): Float64Array {
  const k = rhs.length;
  const a = gram.map((row, i) => {
    const r = row.slice();
    r[i] += 1e-8;
    return r;
  });
  const b = Array.from(rhs);
  for (let col = 0; col < k; col++) {
    let pivot = col;
    for (let r = col + 1; r < k; r++) if (Math.abs(a[r][col]) > Math.abs(a[pivot][col])) pivot = r;
    [a[col], a[pivot]] = [a[pivot], a[col]];
    [b[col], b[pivot]] = [b[pivot], b[col]];
    const div = a[col][col] || 1e-12;
    for (let c = col; c < k; c++) a[col][c] /= div;
    b[col] /= div;
    for (let r = 0; r < k; r++) {
      if (r === col) continue;
      const f = a[r][col];
      for (let c = col; c < k; c++) a[r][c] -= f * a[col][c];
      b[r] -= f * b[col];
    }
  }
  return Float64Array.from(b);
}

export interface Field {
  names: string[];
  k: number;
  d: number;
  directions: Float64Array[];
  gram: number[][];
  onset: Float64Array;
  decay: Float64Array;
  valencePrior: Float64Array;
  valence: Float64Array | null;
  baseline: Float64Array;
  scale: Float64Array;
  W: number[][];
  gamma: number;
  P: Float64Array;
  a: Float64Array;
  m: Float64Array;
  t: number;
}

export function makeField(pack: WorldPack): Field {
  const k = pack.names.length;
  const d = pack.hidden_size;
  const directions: Float64Array[] = [];
  for (let i = 0; i < k; i++) directions.push(Float64Array.from(pack.directions.slice(i * d, (i + 1) * d)));
  const gram = pack.gram.map((row) => row.slice());
  const W = gram.map((row, i) =>
    row.map((g, j) => (i === j ? 0 : -CFG.inhibition * Math.max(0, -g))),
  );
  return {
    names: pack.names.slice(),
    k,
    d,
    directions,
    gram,
    onset: Float64Array.from(pack.onset),
    decay: Float64Array.from(pack.decay),
    valencePrior: Float64Array.from(pack.valence_prior),
    valence: pack.valence ? Float64Array.from(pack.valence) : null,
    baseline: Float64Array.from(pack.baseline),
    scale: Float64Array.from(pack.projection_scale),
    W,
    gamma: Math.LN2 / CFG.halfLife,
    P: zeros(d),
    a: zeros(k),
    m: zeros(k),
    t: 0,
  };
}

export function coordinates(field: Field, vector: Float64Array): Float64Array {
  const dots = zeros(field.k);
  for (let i = 0; i < field.k; i++) dots[i] = dot(field.directions[i], vector);
  return solveGram(field.gram, dots);
}

export function elapse(field: Field, dt: number): void {
  if (dt <= 0) return;
  const n = Math.max(1, Math.ceil(dt / CFG.substep));
  const h = dt / n;
  const half = Math.exp((-field.gamma * h) / 2);
  const moodKeep = Math.exp(-h / CFG.moodTau);
  for (let step = 0; step < n; step++) {
    for (let i = 0; i < field.d; i++) field.P[i] *= half;
    const u = coordinates(field, field.P);
    for (let i = 0; i < field.k; i++) {
      const drive = Math.tanh(CFG.beta * u[i]);
      const tau = drive > field.a[i] ? field.onset[i] : field.decay[i];
      field.a[i] = drive + (field.a[i] - drive) * Math.exp(-h / tau);
    }
    const pos = Float64Array.from(field.a, (v) => Math.max(0, v));
    const inhib = zeros(field.k);
    for (let i = 0; i < field.k; i++) {
      let s = 0;
      for (let j = 0; j < field.k; j++) s += field.W[i][j] * pos[j];
      inhib[i] = s;
    }
    for (let i = 0; i < field.k; i++) {
      field.a[i] = Math.min(1.5, Math.max(-1.5, field.a[i] + h * inhib[i]));
    }
    for (let i = 0; i < field.k; i++) {
      field.m[i] = field.a[i] + (field.m[i] - field.a[i]) * moodKeep;
      field.m[i] = Math.min(1.5, Math.max(-1.5, field.m[i]));
    }
    for (let i = 0; i < field.d; i++) field.P[i] *= half;
  }
  field.t += dt;
}

export function conflictOf(a: Float64Array, gram: number[][]): number {
  let c = 0;
  for (let i = 0; i < a.length; i++) {
    if (a[i] <= 0) continue;
    for (let j = i + 1; j < a.length; j++) {
      if (a[j] <= 0) continue;
      c += Math.max(0, -gram[i][j]) * a[i] * a[j];
    }
  }
  return c;
}

export function blend(field: Field): Float64Array {
  const w = CFG.moodWeight;
  const out = zeros(field.k);
  for (let i = 0; i < field.k; i++) out[i] = (1 - w) * field.a[i] + w * field.m[i];
  return out;
}

export function latent(field: Field, coords: Float64Array): Float64Array {
  const out = zeros(field.d);
  for (let i = 0; i < field.k; i++) {
    const dir = field.directions[i];
    for (let j = 0; j < field.d; j++) out[j] += coords[i] * dir[j];
  }
  return out;
}

function significance(arousal: number, novelty: number, valence: number, relevance: number, rehearsals: number): number {
  return (
    CFG.arousalW * Math.max(0, arousal) +
    CFG.noveltyW * Math.max(0, novelty) +
    CFG.valenceW * Math.abs(valence) +
    CFG.relevanceW * Math.max(0, relevance) +
    CFG.rehearsalW * Math.max(0, rehearsals)
  );
}

function stability(sig: number): number {
  return Math.min(CFG.tauMax, CFG.tauMin * Math.exp(CFG.tauGrowth * Math.max(0, sig)));
}

export function strengthAt(tr: Trace, now: number): number {
  const age = now - tr.tRef;
  if (age <= 0) return tr.strength0;
  return tr.strength0 * Math.exp(-age / tr.tau);
}

export class Life {
  readonly pack: WorldPack;
  readonly field: Field;
  readonly topics: Record<string, Float64Array>;
  traces: Trace[] = [];
  forgotten: { text: string; at: number }[] = [];
  messages: { role: string; content: string }[] = [];
  lastHidden: Float64Array | null = null;
  /** Semantic vector of the last stored trace. Separate from the field's hidden size. */
  lastSemantic: Float64Array | null = null;
  private pending: {
    user: string;
    semantic: Float64Array;
    z: Float64Array;
    recalls: Recall[];
    thought: Thought;
  } | null = null;
  velocity = zeros(0);
  prevEmotion: Float64Array;
  charge = 0;
  /** Relationship substrate. Persists for the life of this page session. */
  readonly relations = new RelationBook();
  lastBubble: Bubble | null = null;
  private nextId = 1;
  private rng: () => number;
  private sparks: Float64Array[] = [];
  private sparkLabels: string[] = [];

  constructor(pack: WorldPack, seed = 1) {
    this.pack = pack;
    this.field = makeField(pack);
    this.topics = {};
    for (const [name, vec] of Object.entries(pack.topics)) this.topics[name] = Float64Array.from(vec);
    this.prevEmotion = zeros(pack.hidden_size);
    this.velocity = zeros(pack.hidden_size);
    this.rng = mulberry32(seed);
    const d = pack.hidden_size;
    const flat = pack.sparks.vectors;
    const n = pack.sparks.labels.length;
    for (let i = 0; i < n; i++) this.sparks.push(Float64Array.from(flat.slice(i * d, (i + 1) * d)));
    this.sparkLabels = pack.sparks.labels.slice();
  }

  encode(text: string): Float64Array {
    const low = text.toLowerCase();
    const coords = zeros(this.field.k);
    let topic: Float64Array | null = null;
    for (const rule of this.pack.rules) {
      if (low.includes(rule.needle)) {
        for (const [name, mag] of Object.entries(rule.weights)) {
          const idx = this.field.names.indexOf(name);
          if (idx >= 0) coords[idx] = mag;
        }
        topic = this.topics[rule.topic] ?? null;
        break;
      }
    }
    const hidden = latent(this.field, coords);
    if (topic) for (let i = 0; i < hidden.length; i++) hidden[i] += topic[i];
    return hidden;
  }

  private appraise(hidden: Float64Array): { force: Float64Array; z: Float64Array } {
    const centered = zeros(this.field.d);
    for (let i = 0; i < this.field.d; i++) centered[i] = hidden[i] - this.field.baseline[i];
    const z = coordinates(this.field, centered);
    for (let i = 0; i < z.length; i++) {
      z[i] /= Math.max(this.field.scale[i], 1e-6);
      z[i] = Math.min(4, Math.max(-4, z[i]));
    }
    const force = latent(this.field, z);
    for (let i = 0; i < force.length; i++) force[i] *= CFG.appraisalGain;
    return { force, z };
  }

  private impulse(force: Float64Array): void {
    for (let i = 0; i < this.field.d; i++) this.field.P[i] += force[i];
  }

  pass(seconds: number): void {
    const before = latent(this.field, this.field.a);
    elapse(this.field, seconds);
    this.prune();
    const after = latent(this.field, this.field.a);
    const v = zeros(this.field.d);
    const dt = Math.max(seconds, 1e-6);
    for (let i = 0; i < v.length; i++) v[i] = (after[i] - this.prevEmotion[i]) / dt;
    this.velocity = v;
    this.prevEmotion = after;
  }

  dwell(seconds: number): Thought[] {
    const thoughts: Thought[] = [];
    let left = seconds;
    while (left > 1e-9) {
      const step = Math.min(CFG.dwellStep, left);
      this.pass(step);
      const ctx = this.lastHidden ?? latent(this.field, this.field.m);
      thoughts.push(this.dream(ctx, step, this.lastSemantic));
      left -= step;
    }
    return thoughts;
  }

  respond(text: string, compare = false): Turn {
    const hidden = this.encode(text);
    const centered = zeros(this.field.d);
    for (let i = 0; i < this.field.d; i++) centered[i] = hidden[i] - this.field.baseline[i];
    const { force, z } = this.appraise(hidden);
    this.impulse(force);
    this.pass(CFG.settle);
    const recalls = this.recall(centered, this.field.a, this.field.t);
    for (const item of recalls) {
      const kick = zeros(this.field.d);
      const scale = CFG.reevoke * item.strength * Math.max(0, item.cosine) * item.trace.confidence;
      for (let i = 0; i < kick.length; i++) kick[i] = scale * item.trace.emotionLatent[i];
      this.impulse(kick);
      this.rehearse(item.trace, this.field.t);
    }
    if (recalls.length) this.pass(CFG.reevokeSettle);
    const thought = this.dream(centered, CFG.settle);
    const delta = this.steering(thought, recalls);
    const unsteered = compare ? this.speak(text, null) : "";
    const reply = this.speak(text, delta);
    const replyH = this.encode(reply);
    const replyC = zeros(this.field.d);
    for (let i = 0; i < this.field.d; i++) replyC[i] = replyH[i] - this.field.baseline[i];
    const mixed = zeros(this.field.d);
    for (let i = 0; i < mixed.length; i++) mixed[i] = 0.7 * centered[i] + 0.3 * replyC[i];
    const key = unit(mixed);
    const relevance = this.lastHidden ? Math.max(0, dot(unit(key), unit(this.lastHidden))) : 0;
    this.store(text, reply, key, relevance);
    this.lastHidden = clone(centered);
    this.messages.push({ role: "user", content: text }, { role: "assistant", content: reply });
    if (this.messages.length > 12) this.messages = this.messages.slice(-12);
    return {
      user: text,
      reply,
      unsteered,
      appraisal: z,
      emotion: clone(this.field.a),
      mood: clone(this.field.m),
      conflict: conflictOf(this.field.a, this.field.gram),
      intensity: norm(this.field.a),
      valence: this.valence(),
      recalls,
      thought,
      steeringNorm: norm(delta),
      time: this.field.t,
    };
  }

  /**
   * Update pressure, memory, and the thought from a measured appraisal, then
   * return the blend that should bias the real model's logits. `semantic` is
   * the embedder vector used for recall; it is not the residual stream.
   */
  openTurn(text: string, appraisal: Float64Array, semantic: Float64Array): {
    coeffs: Float64Array;
    recalls: Recall[];
    thought: Thought;
    appraisal: Float64Array;
    bubble: Bubble | null;
  } {
    const z = zeros(this.field.k);
    const n = Math.min(z.length, appraisal.length);
    for (let i = 0; i < n; i++) z[i] = Math.min(4, Math.max(-4, appraisal[i]));
    const force = latent(this.field, z);
    for (let i = 0; i < force.length; i++) force[i] *= CFG.appraisalGain;
    this.impulse(force);
    this.pass(CFG.settle);
    const query = norm(semantic) > 1e-8 ? semantic : zeros(1);
    const recalls = norm(semantic) > 1e-8 ? this.recall(query, this.field.a, this.field.t) : [];
    for (const item of recalls) {
      const kick = zeros(this.field.d);
      const scale = CFG.reevoke * item.strength * Math.max(0, item.cosine) * item.trace.confidence;
      for (let i = 0; i < kick.length; i++) kick[i] = scale * item.trace.emotionLatent[i];
      this.impulse(kick);
      this.rehearse(item.trace, this.field.t);
    }
    if (recalls.length) this.pass(CFG.reevokeSettle);
    const anchor = latent(this.field, this.field.a);
    const thought = this.dream(anchor, CFG.settle, norm(semantic) > 1e-8 ? semantic : null);
    this.pass(0.8);
    const coeffs = this.lifeCoeffs(thought);
    this.pending = {
      user: text,
      semantic: norm(semantic) > 1e-8 ? unit(semantic) : zeros(0),
      z: clone(z),
      recalls,
      thought,
    };
    return { coeffs, recalls, thought, appraisal: z, bubble: this.lastBubble };
  }

  /**
   * Emotion blend plus the surfaced thought, one logit-space steer.
   *
   * HEURISTIC stand-in for the Python RMSNorm write gate. The ONNX graph
   * has no residual stream, so the thought is projected onto the emotion
   * basis and added to the feeling. The 0.35 scale is not a trained gate.
   * Benefit and risk never enter this vector; only what surfaced does.
   */
  private lifeCoeffs(thought: Thought): Float64Array {
    const coeffs = blend(this.field);
    if (thought.salience > 0 && thought.vector.length === this.field.d) {
      const loads = coordinates(this.field, thought.vector);
      const scale = CFG.thoughtChannel * thought.salience;
      for (let i = 0; i < coeffs.length; i++) coeffs[i] += scale * loads[i];
    }
    return coeffs;
  }

  /** Store the real reply against the semantic vector of this turn. */
  closeTurn(reply: string, replySemantic: Float64Array, unsteered = ""): Turn {
    const pending = this.pending;
    const user = pending?.user ?? "";
    const z = pending?.z ?? zeros(this.field.k);
    const userSem = pending?.semantic ?? zeros(0);
    let key = userSem;
    if (norm(replySemantic) > 1e-8 && userSem.length === replySemantic.length && userSem.length > 0) {
      const replyU = unit(replySemantic);
      const mixed = zeros(userSem.length);
      for (let i = 0; i < mixed.length; i++) mixed[i] = 0.7 * userSem[i] + 0.3 * replyU[i];
      key = unit(mixed);
    } else if (norm(replySemantic) > 1e-8 && userSem.length === 0) {
      key = unit(replySemantic);
    }
    const relevance = this.lastSemantic && key.length === this.lastSemantic.length ? Math.max(0, dot(unit(key), unit(this.lastSemantic))) : 0;
    if (norm(key) > 1e-8) this.store(user, reply, key, relevance);
    if (norm(key) > 1e-8) this.lastSemantic = clone(unit(key));
    this.lastHidden = latent(this.field, z);
    this.messages.push({ role: "user", content: user }, { role: "assistant", content: reply });
    if (this.messages.length > 12) this.messages = this.messages.slice(-12);
    this.pending = null;
    return {
      user,
      reply,
      unsteered,
      appraisal: z,
      emotion: clone(this.field.a),
      mood: clone(this.field.m),
      conflict: conflictOf(this.field.a, this.field.gram),
      intensity: norm(this.field.a),
      valence: this.valence(),
      recalls: pending?.recalls ?? [],
      thought: pending?.thought ?? quiet(this.field.d),
      steeringNorm: norm(blend(this.field)),
      time: this.field.t,
    };
  }

  private valence(): number {
    const emo = latent(this.field, this.field.a);
    if (this.field.valence) return dot(emo, this.field.valence);
    return dot(this.field.a, this.field.valencePrior);
  }

  private speak(user: string, steer: Float64Array | null): string {
    const context = this.encode(user);
    const coef = coordinates(this.field, context);
    const topic = zeros(this.field.d);
    const span = latent(this.field, coef);
    for (let i = 0; i < topic.length; i++) topic[i] = context[i] - span[i];
    const drive = clone(topic);
    if (steer) for (let i = 0; i < drive.length; i++) drive[i] += steer[i];
    if (norm(drive) < 1e-8) return this.pack.replies[0].text;
    const direction = unit(drive);
    let best = this.pack.replies[0].text;
    let score = -1e9;
    for (const reply of this.pack.replies) {
      const s = dot(direction, unit(reply.vector));
      if (s > score) {
        score = s;
        best = reply.text;
      }
    }
    return best;
  }

  private steering(thought: Thought, recalls: Recall[]): Float64Array {
    const delta = zeros(this.field.d);
    const emo = latent(this.field, blend(this.field));
    const en = norm(emo);
    if (en > 1e-8) {
      const gate = Math.tanh(en);
      for (let i = 0; i < delta.length; i++) delta[i] += CFG.emotionAlpha * gate * (emo[i] / en);
    }
    const tn = norm(thought.vector);
    if (thought.salience > 0 && tn > 1e-8) {
      for (let i = 0; i < delta.length; i++) delta[i] += CFG.subAlpha * thought.salience * (thought.vector[i] / tn);
    }
    const mem = zeros(this.field.d);
    let mass = 0;
    for (const item of recalls) {
      if (item.cosine <= 0) continue;
      const w = item.cosine * item.strength * item.trace.confidence;
      const key = unit(item.trace.key);
      for (let i = 0; i < mem.length; i++) mem[i] += w * key[i];
      mass += w;
    }
    const mn = norm(mem);
    if (mn > 1e-8 && mass > 0) {
      const gate = Math.tanh(mass);
      for (let i = 0; i < delta.length; i++) delta[i] += CFG.memAlpha * gate * (mem[i] / mn);
    }
    return delta;
  }

  private recall(query: Float64Array, emotion: Float64Array, now: number): Recall[] {
    const q = unit(query);
    if (norm(q) < 1e-8) return [];
    const ranked: Recall[] = [];
    for (const tr of this.traces) {
      const weight = strengthAt(tr, now);
      if (weight < CFG.forget) continue;
      const sim = dot(q, unit(tr.key));
      if (sim < CFG.minCosine) continue;
      let emo = 0;
      if (norm(emotion) >= 0.05 && norm(tr.emotion) >= 0.05) emo = dot(unit(emotion), unit(tr.emotion));
      const factor = Math.max(0.05, 1 + CFG.moodCongruent * emo);
      ranked.push({ trace: tr, score: sim * weight * factor, cosine: sim, strength: weight });
    }
    ranked.sort((a, b) => b.score - a.score);
    return ranked.slice(0, CFG.recallK);
  }

  private rehearse(tr: Trace, now: number): void {
    const remaining = strengthAt(tr, now);
    tr.rehearsals += 1;
    tr.significance = significance(tr.arousal, tr.novelty, tr.valence, tr.relevance, tr.rehearsals);
    tr.tau = stability(tr.significance);
    tr.strength0 = remaining * (1 + CFG.rehearsalBoost);
    tr.tRef = now;
    tr.faded = false;
  }

  private store(user: string, reply: string, key: Float64Array, relevance: number): void {
    if (norm(key) < 1e-8) return;
    if (this.traces.length) {
      let best = 0;
      let j = 0;
      for (let i = 0; i < this.traces.length; i++) {
        const s = dot(unit(this.traces[i].key), key);
        if (s > best) {
          best = s;
          j = i;
        }
      }
      if (best >= CFG.consolidate && this.traces[j].source === "lived") {
        this.rehearse(this.traces[j], this.field.t);
        const text = `User: ${user}\nSelf: ${reply}`;
        if (text.length > this.traces[j].text.length) this.traces[j].text = text;
        this.relations.observe({
          text: user,
          semantic: key,
          hidden: latent(this.field, this.field.a),
          now: this.field.t,
          salience: this.traces[j].significance,
          memoryId: this.traces[j].id,
        });
        return;
      }
    }
    const emotion = clone(this.field.a);
    const emotionLatent = latent(this.field, this.field.a);
    const arousal = norm(emotion);
    let novelty = 1;
    if (this.traces.length) {
      let max = 0;
      for (const tr of this.traces) max = Math.max(max, dot(tr.key, key));
      novelty = 1 - Math.max(0, max);
    }
    const sig = significance(arousal, novelty, this.valence(), relevance, 0);
    const tr: Trace = {
      id: this.nextId++,
      text: `User: ${user}\nSelf: ${reply}`,
      key,
      emotion,
      emotionLatent,
      arousal,
      valence: this.valence(),
      novelty,
      relevance,
      significance: sig,
      strength0: 1 + CFG.strengthGain * sig,
      tau: stability(sig),
      tRef: this.field.t,
      rehearsals: 0,
      source: "lived",
      confidence: 1,
      faded: false,
    };
    this.traces.push(tr);
    this.relations.observe({
      text: user,
      semantic: key,
      hidden: emotionLatent,
      now: this.field.t,
      salience: sig,
      memoryId: tr.id,
    });
  }

  private prune(): void {
    const now = this.field.t;
    const kept: Trace[] = [];
    for (const tr of this.traces) {
      const w = strengthAt(tr, now);
      if (w < CFG.forget) this.forgotten.push({ text: tr.text, at: now });
      else {
        tr.faded = w < CFG.fade;
        kept.push(tr);
      }
    }
    this.traces = kept;
    if (this.forgotten.length > 12) this.forgotten = this.forgotten.slice(-12);
  }

  private dream(context: Float64Array, dt: number, semantic: Float64Array | null = null): Thought {
    const arousal = norm(this.field.a);
    const sea = this.sea(semantic != null && norm(semantic) > 1e-8, arousal);
    const emoVec = latent(this.field, this.field.a);
    const moodVec = latent(this.field, this.field.m);
    const pieces: Piece[] = sea.map((item) => ({
      v: item.v,
      sem: item.sem,
      source: item.source,
      gloss: item.gloss,
      id: item.id,
      confidence: item.id == null ? (item.source === "spark" ? 0.25 : 0.05) : (this.traces.find((trace) => trace.id === item.id)?.confidence ?? 1),
      relationIds: [],
      memoryIds: item.id == null ? [] : [item.id],
    }));
    const alive = this.relations.alive(this.field.t);
    const sampled = new Set(pieces.filter((piece) => piece.id != null).map((piece) => piece.id as number));
    const ranked = alive
      .filter((rel) => !rel.memoryIds.length || !sampled.size || rel.memoryIds.some((id) => sampled.has(id)))
      .map((rel) => {
        let align = 1;
        if (norm(emoVec) > 0 && norm(rel.hidden) > 0 && rel.hidden.length === emoVec.length) {
          align = Math.exp(CFG.sampleBias * dot(unit(rel.hidden), unit(emoVec)));
        }
        return { rel, weight: Math.max(rel.strength, 1e-6) * align };
      })
      .sort((a, b) => b.weight - a.weight)
      .slice(0, Math.max(CFG.seaMemory, 1) + 2);
    for (const { rel } of ranked) {
      pieces.push({
        v: rel.hidden.length === this.field.d ? unit(rel.hidden) : unit(rel.semantic),
        sem: rel.semantic,
        source: "relation",
        gloss: rel.label,
        id: null,
        confidence: Math.min(1, Math.max(0, rel.strength)),
        relationIds: [rel.id],
        memoryIds: rel.memoryIds.slice(),
      });
    }
    if (!pieces.length) {
      this.lastBubble = null;
      return quiet(this.field.d);
    }
    const futures = buildFutures(pieces, arousal, this.rng, CFG.futureNoise);
    const filtered = filterFutures({
      futures,
      context,
      semantic: semantic && norm(semantic) > 1e-8 ? semantic : null,
      emotion: emoVec,
      mood: moodVec,
      velocity: this.velocity,
      charge: this.charge,
      dt,
      rng: this.rng,
      arousal,
      l1: CFG.l1,
      l2: CFG.l2,
      surpriseRate: CFG.surpriseRate,
      surpriseJitter: CFG.surpriseJitter,
      conflict: conflictOf(this.field.a, this.field.gram),
    });
    this.charge = filtered.charge;
    this.lastBubble = filtered.bubble;
    const rel = filtered.pool;
    const surprise = filtered.surprise;
    if (!rel.length) return quiet(this.field.d);
    let chosen = rel[0];
    let blended = false;
    let vector = unit(chosen.v);
    let source = chosen.source;
    let gloss = chosen.gloss;
    let score = chosen.s;
    let parents: [number, number] | null = null;
    if (rel.length >= 2 && Math.abs(rel[0].s) > 1e-6) {
      const gap = (rel[0].s - rel[1].s) / Math.abs(rel[0].s);
      if (gap < CFG.blendMargin) {
        vector = unit(add(unit(rel[0].v), unit(rel[1].v)));
        source = `${rel[0].source}+${rel[1].source}`;
        gloss = `${rel[0].gloss} ~ ${rel[1].gloss}`;
        blended = true;
        score = 0.5 * (rel[0].s + rel[1].s);
        if (rel[0].id != null && rel[1].id != null) parents = [rel[0].id, rel[1].id];
        chosen = rel[0];
      }
    }
    let salience = Math.min(1, Math.max(0, score));
    if (surprise) salience = Math.max(salience, 0.35);
    if (salience > 0 && norm(vector) > 1e-8) {
      const kick = zeros(this.field.d);
      const u = unit(vector);
      for (let i = 0; i < kick.length; i++) kick[i] = CFG.thoughtForce * salience * u[i];
      this.impulse(kick);
    }
    if (blended && parents && rel[0].source === "memory" && rel[1].source === "memory") {
      const a = this.traces.find((t) => t.id === parents![0]);
      const b = this.traces.find((t) => t.id === parents![1]);
      if (a && b) this.imagine(a, b, gloss);
    }
    const used = blended && rel.length >= 2 ? rel.slice(0, 2) : rel.slice(0, 1);
    const relationIds = used.flatMap((piece) => piece.relationIds);
    if (relationIds.length) this.relations.rehearse(relationIds, this.field.t);
    return { vector, source, gloss, salience, surprise, blended };
  }

  private sea(semanticMode = false, arousal = 0): { v: Float64Array; source: string; gloss: string; id: number | null; sem: Float64Array | null }[] {
    const out: { v: Float64Array; source: string; gloss: string; id: number | null; sem: Float64Array | null }[] = [];
    const bias = unit(latent(this.field, this.field.a));
    const nNoise = CFG.seaNoise + Math.floor(CFG.noiseFromArousal * Math.max(0, arousal));
    for (let n = 0; n < nNoise; n++) {
      const v = zeros(this.field.d);
      for (let i = 0; i < v.length; i++) v[i] = gauss(this.rng);
      let u = unit(v);
      if (norm(bias) > 0) {
        for (let i = 0; i < u.length; i++) u[i] += CFG.noiseBias * bias[i];
        u = unit(u);
      }
      out.push({ v: u, source: "noise", gloss: "flicker", id: null, sem: null });
    }
    const pool = this.traces.filter((t) => strengthAt(t, this.field.t) >= CFG.forget);
    if (pool.length && CFG.seaMemory > 0) {
      const weights = pool.map((t) => {
        let w = Math.max(strengthAt(t, this.field.t), 1e-6) * Math.max(t.confidence, 0.05);
        if (semanticMode && norm(t.emotion) > 1e-6 && norm(this.field.a) > 1e-6) {
          w *= Math.exp(CFG.sampleBias * dot(unit(t.emotion), unit(this.field.a)));
        } else if (!semanticMode && norm(bias) > 0 && t.key.length === bias.length) {
          w *= Math.exp(CFG.sampleBias * dot(unit(t.key), bias));
        }
        return w;
      });
      const take = Math.min(CFG.seaMemory, pool.length);
      for (const idx of weightedSample(weights, take, this.rng)) {
        const tr = pool[idx];
        const gloss = tr.text.replace(/\s+/g, " ").slice(0, 72);
        if (semanticMode) {
          out.push({ v: unit(tr.emotionLatent), source: "memory", gloss, id: tr.id, sem: unit(tr.key) });
        } else {
          out.push({ v: unit(tr.key), source: "memory", gloss, id: tr.id, sem: null });
        }
      }
    }
    if (this.sparks.length && CFG.seaSparks > 0) {
      const poolN = Math.min(CFG.sparkPool, this.sparks.length);
      const ids = sampleUniform(this.sparks.length, poolN, this.rng);
      const rows = ids.map((i) => this.sparks[i]);
      let probs: number[];
      if (norm(bias) > 0) {
        const scores = rows.map((r) => dot(r, bias));
        probs = softmax(scores, CFG.sampleTemp);
      } else probs = rows.map(() => 1 / rows.length);
      const take = Math.min(CFG.seaSparks, rows.length);
      for (const local of weightedSample(probs, take, this.rng)) {
        out.push({
          v: unit(rows[local]),
          source: "spark",
          gloss: (this.sparkLabels[ids[local]] || "spark").slice(0, 24),
          id: null,
          sem: null,
        });
      }
    }
    return out;
  }

  private imagine(a: Trace, b: Trace, gloss: string): void {
    const imagined = this.traces.filter((t) => t.source === "imagined").length;
    if (this.traces.length && imagined / this.traces.length >= CFG.maxImagined) return;
    const key = unit(add(a.key, b.key));
    const emotion = zeros(this.field.k);
    const latentV = zeros(this.field.d);
    for (let i = 0; i < emotion.length; i++) emotion[i] = 0.5 * (a.emotion[i] + b.emotion[i]);
    for (let i = 0; i < latentV.length; i++) latentV[i] = 0.5 * (a.emotionLatent[i] + b.emotionLatent[i]);
    const arousal = norm(emotion);
    const sig = CFG.imaginedScale * significance(arousal, 0.5, 0.5 * (a.valence + b.valence), 0, 0);
    this.traces.push({
      id: this.nextId++,
      text: `imagined: ${gloss}`,
      key,
      emotion,
      emotionLatent: latentV,
      arousal,
      valence: 0.5 * (a.valence + b.valence),
      novelty: 0.5,
      relevance: 0,
      significance: sig,
      strength0: 1 + CFG.strengthGain * sig,
      tau: stability(sig),
      tRef: this.field.t,
      rehearsals: 0,
      source: "imagined",
      confidence: CFG.imaginedConf,
      faded: false,
    });
  }
}

function quiet(d: number): Thought {
  return { vector: zeros(d), source: "none", gloss: "(quiet)", salience: 0, surprise: false, blended: false };
}

function add(a: Float64Array, b: Float64Array): Float64Array {
  const o = zeros(a.length);
  for (let i = 0; i < a.length; i++) o[i] = a[i] + b[i];
  return o;
}

function weightedSample(weights: number[], take: number, rng: () => number): number[] {
  const picked: number[] = [];
  const w = weights.slice();
  for (let n = 0; n < take; n++) {
    const total = w.reduce((s, v) => s + (v > 0 ? v : 0), 0);
    if (total <= 0) break;
    let r = rng() * total;
    let idx = 0;
    for (; idx < w.length; idx++) {
      if (w[idx] <= 0) continue;
      r -= w[idx];
      if (r <= 0) break;
    }
    idx = Math.min(idx, w.length - 1);
    picked.push(idx);
    w[idx] = 0;
  }
  return picked;
}

function sampleUniform(n: number, take: number, rng: () => number): number[] {
  const bag = Array.from({ length: n }, (_, i) => i);
  for (let i = bag.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    [bag[i], bag[j]] = [bag[j], bag[i]];
  }
  return bag.slice(0, take);
}

/** Evenly spaced circle, ordered by the Gram matrix's 2D embedding so opposed pairs land apart. */
export function layoutEmotions(gram: number[][]): { x: number; y: number }[] {
  const k = gram.length;
  const angles = embeddingAngles(gram);
  const order = angles.map((angle, index) => ({ angle, index })).sort((p, q) => p.angle - q.angle);
  const placed = new Array<{ x: number; y: number }>(k);
  order.forEach((item, rank) => {
    const angle = -Math.PI / 2 + (rank / k) * Math.PI * 2;
    placed[item.index] = { x: Math.cos(angle), y: Math.sin(angle) };
  });
  return placed;
}

function embeddingAngles(gram: number[][]): number[] {
  const k = gram.length;
  const vals = new Array(k).fill(0);
  const vecs = Array.from({ length: k }, (_, i) => {
    const v = new Array(k).fill(0);
    v[i] = 1;
    return v;
  });
  const a = gram.map((row) => row.slice());
  for (let sweep = 0; sweep < 14; sweep++) {
    for (let p = 0; p < k; p++) {
      for (let q = p + 1; q < k; q++) {
        if (Math.abs(a[p][q]) < 1e-12) continue;
        const tau = (a[q][q] - a[p][p]) / (2 * a[p][q] || 1e-12);
        const t = tau >= 0 ? 1 / (tau + Math.sqrt(1 + tau * tau)) : -1 / (-tau + Math.sqrt(1 + tau * tau));
        const c = 1 / Math.sqrt(1 + t * t);
        const s = t * c;
        for (let i = 0; i < k; i++) {
          const aip = a[i][p];
          const aiq = a[i][q];
          a[i][p] = c * aip - s * aiq;
          a[i][q] = s * aip + c * aiq;
        }
        for (let i = 0; i < k; i++) {
          const api = a[p][i];
          const aqi = a[q][i];
          a[p][i] = c * api - s * aqi;
          a[q][i] = s * api + c * aqi;
        }
        for (let i = 0; i < k; i++) {
          const vip = vecs[i][p];
          const viq = vecs[i][q];
          vecs[i][p] = c * vip - s * viq;
          vecs[i][q] = s * vip + c * viq;
        }
      }
    }
  }
  for (let i = 0; i < k; i++) vals[i] = a[i][i];
  const order = vals.map((v, i) => [v, i] as const).sort((x, y) => y[0] - x[0]);
  const i0 = order[0][1];
  const i1 = order[1][1];
  return vecs.map((row) => Math.atan2(row[i1] * Math.sqrt(Math.max(vals[i1], 0)), row[i0] * Math.sqrt(Math.max(vals[i0], 0))));
}
