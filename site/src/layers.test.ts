import assert from "node:assert/strict";
import { test } from "node:test";
import { RelationBook, buildFutures, filterFutures, heuristicMentions, type Piece } from "./layers.ts";

const rng = () => 0.5;

function axis(n: number, i: number, sign = 1): Float64Array {
  const v = new Float64Array(n);
  v[i] = sign;
  return v;
}

function piece(partial: Partial<Piece> & Pick<Piece, "v" | "gloss" | "source">): Piece {
  return {
    sem: null,
    id: null,
    confidence: 1,
    relationIds: [],
    memoryIds: [],
    ...partial,
  };
}

function run(futures: Piece[], extra: Partial<Parameters<typeof filterFutures>[0]> = {}) {
  const dim = futures[0].v.length;
  return filterFutures({
    futures,
    context: extra.context ?? axis(dim, 0),
    semantic: null,
    emotion: extra.emotion ?? new Float64Array(dim),
    mood: extra.mood ?? new Float64Array(dim),
    velocity: new Float64Array(dim),
    charge: 0,
    dt: 0,
    rng,
    arousal: 0,
    l1: 8,
    l2: 1,
    surpriseRate: 0,
    surpriseJitter: 0,
    ...extra,
  });
}

test("heuristic mentions find a friend and are not a model judgment", () => {
  const found = heuristicMentions("My closest friend died this morning.");
  assert.ok(found.some((item) => item.label === "friend" && item.kind === "person"));
});

test("a felt link outlasts a flat one", () => {
  const book = new RelationBook();
  book.observe({
    text: "flat",
    semantic: axis(4, 0),
    hidden: axis(4, 0),
    now: 0,
    salience: 0,
    memoryId: 1,
    mentions: [{ label: "flat", kind: "idea" }],
  });
  book.observe({
    text: "felt",
    semantic: axis(4, 1),
    hidden: axis(4, 1),
    now: 0,
    salience: 3,
    memoryId: 2,
    mentions: [{ label: "felt", kind: "idea" }],
  });
  const labels = new Set(book.alive(500).map((item) => item.label));
  assert.ok(labels.has("felt"));
  assert.equal(labels.has("flat"), false);
});

test("a linked person pulls the surfaced future", () => {
  const park = piece({ v: axis(4, 1), gloss: "the park", source: "memory", id: 1, memoryIds: [1] });
  const clips = piece({ v: axis(4, 2), gloss: "paperclips", source: "memory", id: 2, memoryIds: [2] });
  const alone = run([park, clips], { context: axis(4, 0), l2: 1 });
  assert.ok(Math.abs(alone.pool[0].v[0]) < 0.15);

  const friend = piece({
    v: axis(4, 0),
    gloss: "friend",
    source: "relation",
    confidence: 1,
    relationIds: [7],
    memoryIds: [1],
  });
  const futures = buildFutures([park, clips, friend], 0, rng, 0.55);
  const linked = run(futures, { context: axis(4, 0), l2: 1 });
  assert.ok(linked.bubble.surfaced[0].includes("friend"));
  assert.ok(linked.pool[0].v[0] > 0.25);
});

test("accuracy drops noise that matches the turn", () => {
  const result = run([
    piece({ v: axis(4, 0), gloss: "flicker", source: "noise", confidence: 0.05 }),
    piece({ v: axis(4, 1), gloss: "the park", source: "memory", id: 1, confidence: 1 }),
  ]);
  assert.equal(result.bubble.surfaced[0], "the park");
  assert.ok(result.bubble.rows.some((row) => row.status === "pruned-accuracy" && row.source === "noise"));
});

test("risk drops the candidate opposed to mood", () => {
  const mood = axis(4, 0);
  const result = run(
    [
      piece({ v: mood, gloss: "with the mood", source: "memory", id: 1 }),
      piece({ v: axis(4, 0, -1), gloss: "against the mood", source: "memory", id: 2 }),
    ],
    { context: new Float64Array(4), mood },
  );
  assert.equal(result.bubble.surfaced[0], "with the mood");
  assert.ok(result.bubble.rows.some((row) => row.status === "pruned-risk"));
});

test("affect keeps the candidate aligned with the feeling", () => {
  const context = axis(4, 2);
  const emotion = axis(4, 0);
  const aligned = new Float64Array([1, 0, 1, 0]);
  const opposed = new Float64Array([-1, 0, 1, 0]);
  const result = run(
    [
      piece({ v: opposed, gloss: "opposed", source: "memory", id: 1 }),
      piece({ v: aligned, gloss: "aligned", source: "memory", id: 2 }),
    ],
    { context, emotion },
  );
  assert.equal(result.bubble.surfaced[0], "aligned");
});

test("at most two thoughts are marked surfaced", () => {
  const futures = [0, 1, 2, 3, 4, 5].map((i) =>
    piece({ v: axis(4, i % 4), gloss: `m${i}`, source: "memory", id: i, memoryIds: [i] }),
  );
  const result = run(futures, { l1: 6, l2: 2 });
  const surfaced = result.bubble.rows.filter((row) => row.status === "surfaced");
  assert.ok(surfaced.length >= 1 && surfaced.length <= 2);
});
