/**
 * Alan's layered subconscious, in the browser.
 *
 * Same four layers as `vitalis/subconscious.py`: substrate, futures, filters,
 * surfacing. Emotion is an input to every layer. The numbers below are the
 * Python defaults.
 *
 * What is measured here: cosines, mix weights, and the exponential decay of
 * a link's strength. Benefit and risk are heuristics, named in the comments.
 * Entity labels come from `heuristicMentions`, which is a lexicon, not the
 * language model. The phone has no residual stream, so this module does not
 * pretend to host the RMSNorm write gate. The caller turns the surfaced
 * vector into a logit bias.
 */

export interface Piece {
  v: Float64Array;
  sem: Float64Array | null;
  source: string;
  gloss: string;
  id: number | null;
  confidence: number;
  relationIds: number[];
  memoryIds: number[];
}

export interface BubbleRow {
  gloss: string;
  source: string;
  benefit: number;
  risk: number;
  accuracy: number;
  affect: number;
  score: number;
  status: string;
}

export interface Bubble {
  rows: BubbleRow[];
  surfaced: string[];
  noise: number;
  arousal: number;
  notes: string[];
}

export interface AliveRelation {
  id: number;
  kind: string;
  label: string;
  /** Semantic key when the phone embedded the turn, else the hidden vector. */
  semantic: Float64Array;
  /** Emotion latent at encoding. Same width as the field. */
  hidden: Float64Array;
  strength: number;
  memoryIds: number[];
}

const ACCURACY_FLOOR = 0.34;
const RISK_CEILING = 0.72;
const FUTURE_NOISE = 0.55;

const PERSONS = new Set(
  "friend mother father sister brother mom dad parent parents child children son daughter wife husband partner colleague neighbor neighbour doctor teacher boss cousin uncle aunt grandma grandfather grandmother grandpa".split(
    " ",
  ),
);
const STOP = new Set(
  "a an the i me my we our you your he she it they them this that these those is am are was were be been being have has had do did does of to and or but if in on at for with from by as not no yes just so very really hello hi hey there what when where who how why closest always never something anything nothing everything".split(
    " ",
  ),
);

export function heuristicMentions(text: string): { label: string; kind: "person" | "idea" }[] {
  const tokens = text.match(/[A-Za-z][A-Za-z']*/g) ?? [];
  const starts = new Set<string>();
  for (const sentence of text.split(/[.!?]+/)) {
    const match = sentence.trim().match(/^[A-Za-z][A-Za-z']*/);
    if (match) starts.add(match[0]);
  }
  const found: { label: string; kind: "person" | "idea" }[] = [];
  const seen = new Set<string>();
  for (const token of tokens) {
    const low = token.toLowerCase().replace(/'/g, "");
    if (!low || STOP.has(low) || seen.has(low)) continue;
    if (PERSONS.has(low)) {
      found.push({ label: low, kind: "person" });
      seen.add(low);
      continue;
    }
    if (token[0] === token[0].toUpperCase() && token[0] !== token[0].toLowerCase() && !starts.has(token) && token.length >= 2) {
      found.push({ label: low, kind: "person" });
      seen.add(low);
    }
  }
  let ideas = 0;
  for (const token of tokens) {
    const low = token.toLowerCase().replace(/'/g, "");
    if (!low || STOP.has(low) || seen.has(low) || PERSONS.has(low) || low.length < 5) continue;
    found.push({ label: low, kind: "idea" });
    seen.add(low);
    ideas += 1;
    if (ideas >= 4) break;
  }
  return found;
}

interface RelNode {
  id: number;
  kind: string;
  label: string;
  semantic: Float64Array;
  hidden: Float64Array;
  salience: number;
  strength0: number;
  tau: number;
  tRef: number;
  memoryId: number | null;
}

interface RelLink {
  src: number;
  dst: number;
  kind: string;
  weight: number;
  tau: number;
  tRef: number;
}

function strengthAt(strength0: number, tau: number, tRef: number, now: number): number {
  const age = now - tRef;
  if (age <= 0) return strength0;
  if (tau <= 1e-8) return 0;
  return strength0 * Math.exp(-age / tau);
}

function stability(sig: number): number {
  return Math.min(6 * 3600, 80 * Math.exp(1.15 * Math.max(0, sig)));
}

function initialStrength(sig: number): number {
  return 1 + 0.85 * Math.max(0, sig);
}

/** Links between people, events, and ideas. Persists on the Life object. */
export class RelationBook {
  nodes: RelNode[] = [];
  links: RelLink[] = [];
  private next = 1;

  observe(input: {
    text: string;
    semantic: Float64Array;
    hidden: Float64Array;
    now: number;
    salience: number;
    memoryId: number | null;
    mentions?: { label: string; kind: "person" | "idea" }[];
  }): void {
    if (norm(input.semantic) < 1e-8 && norm(input.hidden) < 1e-8) return;
    const salience = Math.max(0, input.salience);
    const event = this.upsertEvent(input.memoryId, clip(input.text), input.semantic, input.hidden, input.now, salience);
    const mentions = input.mentions ?? heuristicMentions(input.text);
    for (const mention of mentions) {
      const node = this.upsertNamed(mention.label, mention.kind, input.semantic, input.hidden, input.now, salience);
      this.upsertLink(event.id, node.id, "about", input.now, salience);
    }
    this.linkSimilar(event, input.now, salience);
  }

  alive(now: number, floor = 0.07): AliveRelation[] {
    const byId = new Map(this.nodes.map((node) => [node.id, node]));
    const out: AliveRelation[] = [];
    for (const node of this.nodes) {
      if (node.kind === "event") continue;
      const strength = strengthAt(node.strength0, node.tau, node.tRef, now);
      if (strength < floor) continue;
      const memoryIds: number[] = [];
      for (const link of this.links) {
        if (link.kind !== "about") continue;
        if (strengthAt(link.weight, link.tau, link.tRef, now) < floor) continue;
        if (link.src !== node.id && link.dst !== node.id) continue;
        const otherId = link.src === node.id ? link.dst : link.src;
        const other = byId.get(otherId);
        if (!other || other.kind !== "event" || other.memoryId == null) continue;
        memoryIds.push(other.memoryId);
      }
      out.push({
        id: node.id,
        kind: node.kind,
        label: node.label,
        semantic: node.semantic,
        hidden: node.hidden,
        strength,
        memoryIds,
      });
    }
    return out;
  }

  rehearse(ids: number[], now: number): void {
    const wanted = new Set(ids);
    for (const node of this.nodes) {
      if (!wanted.has(node.id)) continue;
      const remaining = strengthAt(node.strength0, node.tau, node.tRef, now);
      node.strength0 = remaining * 1.4;
      node.tRef = now;
      node.salience += 0.18;
      node.tau = stability(node.salience);
    }
  }

  private touch(node: RelNode, semantic: Float64Array, hidden: Float64Array, now: number, salience: number): void {
    if (semantic.length === node.semantic.length && norm(semantic) > 0) {
      const mixed = new Float64Array(node.semantic.length);
      const a = unit(node.semantic);
      const b = unit(semantic);
      for (let i = 0; i < mixed.length; i++) mixed[i] = 0.7 * a[i] + 0.3 * b[i];
      node.semantic = unit(mixed);
    }
    if (hidden.length === node.hidden.length) {
      const next = new Float64Array(hidden.length);
      for (let i = 0; i < next.length; i++) next[i] = 0.7 * node.hidden[i] + 0.3 * hidden[i];
      node.hidden = next;
    }
    node.salience = Math.max(node.salience, salience);
    node.tau = stability(node.salience);
    const remaining = strengthAt(node.strength0, node.tau, node.tRef, now);
    node.strength0 = Math.max(remaining, initialStrength(node.salience));
    node.tRef = now;
  }

  private add(kind: string, label: string, semantic: Float64Array, hidden: Float64Array, now: number, salience: number, memoryId: number | null): RelNode {
    const node: RelNode = {
      id: this.next++,
      kind,
      label,
      semantic: unit(semantic),
      hidden: Float64Array.from(hidden),
      salience,
      strength0: initialStrength(salience),
      tau: stability(salience),
      tRef: now,
      memoryId,
    };
    this.nodes.push(node);
    return node;
  }

  private upsertEvent(memoryId: number | null, label: string, semantic: Float64Array, hidden: Float64Array, now: number, salience: number): RelNode {
    if (memoryId != null) {
      const found = this.nodes.find((node) => node.kind === "event" && node.memoryId === memoryId);
      if (found) {
        this.touch(found, semantic, hidden, now, salience);
        found.label = label;
        return found;
      }
    }
    return this.add("event", label, semantic, hidden, now, salience, memoryId);
  }

  private upsertNamed(label: string, kind: string, semantic: Float64Array, hidden: Float64Array, now: number, salience: number): RelNode {
    const found = this.nodes.find((node) => node.kind === kind && node.label === label);
    if (found) {
      this.touch(found, semantic, hidden, now, salience);
      return found;
    }
    return this.add(kind, label, semantic, hidden, now, salience, null);
  }

  private upsertLink(src: number, dst: number, kind: string, now: number, salience: number): void {
    if (src === dst) return;
    const a = Math.min(src, dst);
    const b = Math.max(src, dst);
    const found = this.links.find((link) => link.kind === kind && Math.min(link.src, link.dst) === a && Math.max(link.src, link.dst) === b);
    if (found) {
      const remaining = strengthAt(found.weight, found.tau, found.tRef, now);
      found.weight = Math.max(remaining, initialStrength(salience));
      found.tau = stability(salience);
      found.tRef = now;
      return;
    }
    this.links.push({ src: a, dst: b, kind, weight: initialStrength(salience), tau: stability(salience), tRef: now });
  }

  private linkSimilar(event: RelNode, now: number, salience: number): void {
    for (const other of this.nodes) {
      if (other.kind !== "event" || other.id === event.id) continue;
      if (other.semantic.length === event.semantic.length && cosine(event.semantic, other.semantic) >= 0.55) {
        this.upsertLink(event.id, other.id, "similar", now, salience);
      }
    }
  }
}

export function buildFutures(pieces: Piece[], arousal: number, rng: () => number, futureNoise = FUTURE_NOISE): Piece[] {
  const futures = pieces.slice();
  const memories = pieces.filter((piece) => piece.source === "memory");
  const relations = pieces.filter((piece) => piece.source === "relation");
  const amp = futureNoise * Math.max(0, arousal);
  for (const mem of memories) {
    for (const rel of relations) {
      if (mem.id == null || !rel.memoryIds.includes(mem.id)) continue;
      const sem =
        mem.sem && rel.sem && mem.sem.length === rel.sem.length ? mix(mem.sem, rel.sem, 0.7, 0.3, amp, rng) : null;
      futures.push({
        v: mix(mem.v, rel.v, 0.7, 0.3, amp, rng),
        sem,
        source: "memory+relation",
        gloss: clip(`${mem.gloss} ~ ${rel.gloss}`),
        id: mem.id,
        confidence: clamp01(0.5 * (mem.confidence + rel.confidence)),
        relationIds: rel.relationIds.slice(),
        memoryIds: mem.memoryIds.slice(),
      });
    }
  }
  if (amp > 0 && memories.length) {
    const host = memories[0];
    futures.push({
      v: mix(host.v, host.v, 1, 0, amp, rng),
      sem: host.sem ? mix(host.sem, host.sem, 1, 0, amp, rng) : null,
      source: "memory+noise",
      gloss: clip(`${host.gloss} ~ noise`),
      id: host.id,
      confidence: clamp01(host.confidence * (1 - Math.min(amp, 0.85))),
      relationIds: [],
      memoryIds: host.memoryIds.slice(),
    });
  }
  return futures;
}

interface Scored {
  piece: Piece;
  benefit: number;
  risk: number;
  accuracy: number;
  affect: number;
  score: number;
  status: string;
}

export function filterFutures(input: {
  futures: Piece[];
  context: Float64Array;
  semantic: Float64Array | null;
  emotion: Float64Array;
  mood: Float64Array;
  velocity: Float64Array;
  charge: number;
  dt: number;
  rng: () => number;
  arousal: number;
  l1?: number;
  l2?: number;
  surpriseRate?: number;
  surpriseJitter?: number;
  conflict?: number;
}): { pool: (Piece & { s: number })[]; bubble: Bubble; charge: number; surprise: boolean } {
  const l1 = input.l1 ?? 8;
  const l2 = input.l2 ?? 3;
  const anchor = norm(input.context) > 1e-6 ? input.context : input.emotion;
  const mind = norm(input.velocity) > 1e-6 ? input.velocity : input.mood;
  const scored: Scored[] = input.futures.map((piece) => {
    // Benefit: HEURISTIC. Alignment with the turn (MiniLM cosine when we
    // have one, otherwise the hidden state). Not a measured reward.
    const benefit = input.semantic && piece.sem && piece.sem.length === input.semantic.length
      ? cosine(piece.sem, input.semantic)
      : cosine(piece.v, anchor);
    // Affect: cosine with the current emotion latent.
    const affect = piece.v.length === input.emotion.length ? cosine(piece.v, input.emotion) : 0;
    const mindCos = piece.v.length === mind.length ? cosine(piece.v, mind) : 0;
    // Risk: HEURISTIC. Opposition to the mood or to the recent change.
    let risk = clamp01(0.5 - 0.5 * mindCos);
    if (piece.confidence < 0.2) risk = Math.min(1, risk + 0.15);
    const accuracy = clamp01(piece.confidence);
    const score = 0.5 * benefit + 0.3 * affect + 0.2 * mindCos;
    return { piece, benefit, risk, accuracy, affect, score, status: "candidate" };
  });

  let pool = scored;
  const grounded = pool.filter((item) => item.accuracy >= ACCURACY_FLOOR);
  if (grounded.length) {
    mark(scored, grounded, "pruned-accuracy");
    pool = grounded;
  }
  pool = [...pool].sort((a, b) => b.benefit - a.benefit);
  if (pool.length > l1) {
    mark(scored, pool.slice(0, l1), "pruned-benefit");
    pool = pool.slice(0, l1);
  }
  const safe = pool.filter((item) => item.risk <= RISK_CEILING);
  if (safe.length) {
    mark(scored, safe, "pruned-risk");
    pool = safe;
  } else if (pool.length) {
    pool = [...pool].sort((a, b) => a.risk - b.risk).slice(0, Math.max(1, l2));
    mark(scored, pool, "pruned-risk");
  }
  pool = [...pool].sort((a, b) => b.score - a.score);

  let charge = input.charge;
  const span = input.surpriseJitter ?? 0.25;
  const jitter = span > 0 ? 1 + (input.rng() * 2 - 1) * span : 1;
  charge += (input.surpriseRate ?? 0.2) * Math.max(0, input.dt) * (1 + 0.8 * Math.max(0, input.conflict ?? 0)) * jitter;
  let surprise = false;
  if (charge >= 1 && pool.length > l2) {
    charge = 0;
    surprise = true;
    const lower = pool.slice(Math.floor(pool.length / 2));
    const pick = lower[Math.floor(input.rng() * lower.length)];
    pick.score += 1;
    const top = pool.slice(0, Math.max(l2 - 1, 0));
    if (!top.includes(pick)) top.push(pick);
    top.sort((a, b) => b.score - a.score);
    mark(scored, top, "pruned-affect");
    pool = top;
  } else if (pool.length > l2) {
    mark(scored, pool.slice(0, l2), "pruned-affect");
    pool = pool.slice(0, l2);
  }
  for (const item of pool) if (item.status === "candidate") item.status = "survivor";

  const blended =
    pool.length >= 2 && Math.abs(pool[0].score) > 1e-6 && (pool[0].score - pool[1].score) / Math.abs(pool[0].score) < 0.2;
  const used = blended ? 2 : pool.length ? 1 : 0;
  for (let i = 0; i < used; i++) pool[i].status = "surfaced";
  const surfacedGloss = used === 0 ? [] : blended ? [`${pool[0].piece.gloss} ~ ${pool[1].piece.gloss}`] : [pool[0].piece.gloss];
  const noise = input.futures.filter((piece) => piece.source.includes("noise")).length;
  const bubble: Bubble = {
    rows: scored.map((item) => ({
      gloss: item.piece.gloss,
      source: item.piece.source,
      benefit: item.benefit,
      risk: item.risk,
      accuracy: item.accuracy,
      affect: item.affect,
      score: item.score,
      status: item.status,
    })),
    surfaced: surfacedGloss,
    noise,
    arousal: input.arousal,
    notes: [
      `memories ${input.futures.filter((piece) => piece.source === "memory").length}`,
      `relations ${input.futures.filter((piece) => piece.source === "relation").length}`,
      `futures ${input.futures.length}`,
      `noise ${input.futures.filter((piece) => piece.source === "noise").length}`,
      `arousal ${input.arousal.toFixed(2)}`,
    ],
  };
  return {
    pool: pool.map((item) => ({ ...item.piece, s: item.score })),
    bubble,
    charge,
    surprise,
  };
}

function mark(all: Scored[], kept: Scored[], status: string): void {
  const alive = new Set(kept);
  for (const item of all) {
    if (item.status === "candidate" && !alive.has(item)) item.status = status;
  }
}

function mix(a: Float64Array, b: Float64Array, wa: number, wb: number, amp: number, rng: () => number): Float64Array {
  const left = unit(a);
  const right = unit(b);
  const out = new Float64Array(left.length);
  for (let i = 0; i < out.length; i++) out[i] = wa * left[i] + wb * (right[i] ?? 0);
  if (amp > 0) for (let i = 0; i < out.length; i++) out[i] += amp * gauss(rng);
  return unit(out);
}

function clip(text: string, limit = 72): string {
  const gloss = text.replace(/\s+/g, " ").trim();
  return gloss.length > limit ? gloss.slice(0, limit - 3) + "..." : gloss;
}

function clamp01(value: number): number {
  return Math.min(1, Math.max(0, value));
}

function norm(v: ArrayLike<number>): number {
  let s = 0;
  for (let i = 0; i < v.length; i++) s += v[i] * v[i];
  return Math.sqrt(s);
}

function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

function unit(v: ArrayLike<number>): Float64Array {
  const n = norm(v);
  const out = new Float64Array(v.length);
  if (n < 1e-8) return out;
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

function cosine(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const na = norm(a);
  const nb = norm(b);
  if (na < 1e-8 || nb < 1e-8) return 0;
  return dot(a, b) / (na * nb);
}

function gauss(rng: () => number): number {
  const u = Math.max(1e-12, rng());
  const v = Math.max(1e-12, rng());
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}
