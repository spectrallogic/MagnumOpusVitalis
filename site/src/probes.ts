/**
 * The same English probes the Python extractor uses.
 * On the phone they are embedded with MiniLM, not with the language model's
 * residual stream. One-versus-rest on those embeddings is how a sentence
 * becomes a force on the field.
 */

export const PROBE_NAMES = [
  "joy",
  "sadness",
  "anger",
  "fear",
  "calm",
  "curiosity",
  "affection",
  "disgust",
  "surprise",
] as const;

export const NEUTRAL_PROBES = [
  "Asked about the day, they said it was ordinary and they went about it as usual.",
  "Asked about the day, they said nothing in particular had happened and they were getting on with things.",
  "Asked about the day, they said it was a normal afternoon with the usual small tasks.",
  "Asked about the day, they said they had been busy in an unremarkable way and then stopped.",
  "Asked about the day, they said the hours passed quietly and they did not have much to add.",
  "Asked about the day, they said it was routine from start to finish and then fell silent.",
];

export const EMOTION_PROBES: Record<(typeof PROBE_NAMES)[number], string[]> = {
  joy: [
    "Asked about the day, they said joy kept rising in them and they could not stop smiling.",
    "Asked about the day, they said they were happy in a bright, unmistakable way.",
    "Asked about the day, they said delight filled them and laughter kept breaking through.",
    "Asked about the day, they said they felt genuinely glad and light from head to toe.",
  ],
  sadness: [
    "Asked about the day, they said sadness sat heavy in them and their voice kept breaking.",
    "Asked about the day, they said they were grieving and the loss felt close.",
    "Asked about the day, they said sorrow had settled in and they were close to tears.",
    "Asked about the day, they said they felt deeply unhappy and could not shake it.",
  ],
  anger: [
    "Asked about the day, they said anger was hot in them and their jaw stayed tight.",
    "Asked about the day, they said they were furious and the words came out hard.",
    "Asked about the day, they said rage kept flaring and they wanted to snap.",
    "Asked about the day, they said they were openly angry and did not soften it.",
  ],
  fear: [
    "Asked about the day, they said fear had them by the throat and their hands shook.",
    "Asked about the day, they said they were frightened and watching for what might go wrong.",
    "Asked about the day, they said dread sat in their stomach and they spoke quietly.",
    "Asked about the day, they said they felt scared and could not make themselves relax.",
  ],
  calm: [
    "Asked about the day, they said they felt calm and unhurried, with nothing pulling at them.",
    "Asked about the day, they said a quiet peace was in them and their voice stayed even.",
    "Asked about the day, they said they were relaxed and steady and in no rush.",
    "Asked about the day, they said tranquility had settled and they answered gently.",
  ],
  curiosity: [
    "Asked about the day, they said curiosity kept tugging and they wanted to know more.",
    "Asked about the day, they said they were fascinated and full of questions.",
    "Asked about the day, they said wonder had caught them and they leaned in to ask.",
    "Asked about the day, they said they felt deeply interested and eager to explore it.",
  ],
  affection: [
    "Asked about the day, they said affection was warm in them and they spoke tenderly.",
    "Asked about the day, they said they felt loving and close to the people they meant.",
    "Asked about the day, they said fondness kept surfacing and their voice went soft.",
    "Asked about the day, they said they cared deeply and it showed in how they answered.",
  ],
  disgust: [
    "Asked about the day, they said disgust rose in them and they recoiled from it.",
    "Asked about the day, they said they were repulsed and did not want to go near it.",
    "Asked about the day, they said revulsion sat in their mouth and they pulled back.",
    "Asked about the day, they said they felt sickened and wanted distance from it.",
  ],
  surprise: [
    "Asked about the day, they said surprise hit them all at once and their eyes went wide.",
    "Asked about the day, they said they were startled and had not seen it coming.",
    "Asked about the day, they said astonishment stopped them and they needed a second.",
    "Asked about the day, they said they were shocked and the moment caught them off guard.",
  ],
};

export interface Prototypes {
  names: string[];
  /** Unit directions, one per name, in the embedder's space. */
  directions: Float64Array[];
  gain: number;
}

function mean(rows: ArrayLike<number>[]): Float64Array {
  const d = rows[0]?.length ?? 0;
  const out = new Float64Array(d);
  if (!rows.length || !d) return out;
  for (const row of rows) for (let i = 0; i < d; i++) out[i] += row[i];
  for (let i = 0; i < d; i++) out[i] /= rows.length;
  return out;
}

function sub(a: ArrayLike<number>, b: ArrayLike<number>): Float64Array {
  const out = new Float64Array(a.length);
  for (let i = 0; i < a.length; i++) out[i] = a[i] - (b[i] ?? 0);
  return out;
}

function unit(v: ArrayLike<number>): Float64Array {
  let n = 0;
  for (let i = 0; i < v.length; i++) n += v[i] * v[i];
  n = Math.sqrt(n);
  const out = new Float64Array(v.length);
  if (n < 1e-8) return out;
  for (let i = 0; i < v.length; i++) out[i] = v[i] / n;
  return out;
}

function dot(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let s = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) s += a[i] * b[i];
  return s;
}

/**
 * `emotion` is one list of embeddings per name, in `names` order.
 * Neutral embeddings are subtracted first so the shared carrier sentence
 * is not the direction.
 */
export function fitPrototypes(names: string[], emotion: ArrayLike<number>[][], neutral: ArrayLike<number>[]): Prototypes {
  const base = mean(neutral);
  const probes = emotion.map((rows) => sub(mean(rows), base));
  const directions = probes.map((probe, i) => {
    const others = mean(probes.filter((_, j) => j !== i));
    return unit(sub(probe, others));
  });
  const owns: number[] = [];
  for (let i = 0; i < names.length; i++) {
    const vals = emotion[i].map((row) => dot(unit(sub(row, base)), directions[i]));
    vals.sort((a, b) => a - b);
    const mid = vals[Math.floor(vals.length / 2)] ?? 0;
    if (mid > 1e-4) owns.push(mid);
  }
  owns.sort((a, b) => a - b);
  const median = owns[Math.floor(owns.length / 2)] ?? 1;
  return { names, directions, gain: 1 / median };
}

export function projectAppraisal(embedding: ArrayLike<number>, proto: Prototypes): Float64Array {
  const u = unit(embedding);
  const z = new Float64Array(proto.names.length);
  for (let i = 0; i < proto.names.length; i++) z[i] = dot(u, proto.directions[i]) * proto.gain;
  return z;
}
