import assert from "node:assert/strict";
import { test } from "node:test";
import { elapse, makeField, type WorldPack } from "./engine.ts";

function solo(onset: number, decay: number): WorldPack {
  return {
    kind: "test",
    model_id: "solo",
    layer: 0,
    hidden_size: 4,
    names: ["joy"],
    onset: [onset],
    decay: [decay],
    valence_prior: [0],
    gram: [[1]],
    directions: [1, 0, 0, 0],
    projection_scale: [1],
    baseline: [0, 0, 0, 0],
    residual_rms: 0.5,
    valence: null,
    topics: {},
    rules: [],
    replies: [{ text: "hi", vector: [1, 0, 0, 0] }],
    sparks: { labels: [], vectors: [] },
    mouth: "",
  };
}

test("pressure is half after one half-life", () => {
  const field = makeField(solo(0.8, 18));
  field.P[0] = 2.5;
  elapse(field, 6);
  assert.ok(Math.abs(field.P[0] - 1.25) < 1e-8);
  elapse(field, 6);
  assert.ok(Math.abs(field.P[0] - 0.625) < 1e-8);
});

test("onset matches 1 - exp(-t/tau) while the drive is held", () => {
  const field = makeField(solo(0.28, 7));
  field.gamma = 0;
  const target = 0.5;
  field.P[0] = Math.atanh(target) / 1.25;
  elapse(field, 0.5);
  const expected = target * (1 - Math.exp(-0.5 / 0.28));
  assert.ok(Math.abs(field.a[0] - expected) < 1e-6, `${field.a[0]} vs ${expected}`);
});

test("drop-off is exponential once pressure is gone", () => {
  const field = makeField(solo(2.6, 42));
  field.a[0] = 0.8;
  elapse(field, 3);
  const expected = 0.8 * Math.exp(-3 / 42);
  assert.ok(Math.abs(field.a[0] - expected) < 1e-6);
});
