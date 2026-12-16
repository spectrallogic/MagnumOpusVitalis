import assert from "node:assert/strict";
import test from "node:test";
import { fitPrototypes, projectAppraisal } from "./probes.ts";
import { applyLogitBias, appraiseTokens, parseBias, type BiasMeta, type BiasTable } from "./steer.ts";

function table(): { table: BiasTable; meta: BiasMeta } {
  const names = ["joy", "sadness"];
  const vocab = 4;
  const data = new Int8Array([
    0, 0,
    127, -127,
    -127, 127,
    10, 10,
  ]);
  const meta: BiasMeta = {
    slug: "test",
    model_id: "test",
    onnx_id: "test",
    names,
    vocab,
    scale: 1 / 127,
    appraisal_gain: 10,
    neutral: [0, 0],
    mechanism: "unembedding-logit-bias",
  };
  return { table: { names, vocab, scale: meta.scale, data }, meta };
}

test("logit bias raises the sadness token and lowers the joy token", () => {
  const { table: bias } = table();
  const logits = new Float32Array([0, 0, 0, 0]);
  applyLogitBias(logits, bias, [0, 1], 2);
  assert.ok(logits[2] > 1, `sadness token should rise, got ${logits[2]}`);
  assert.ok(logits[1] < -1, `joy token should fall, got ${logits[1]}`);
  assert.equal(logits[0], 0);
});

test("a zero feeling does not move the distribution", () => {
  const { table: bias } = table();
  const logits = new Float32Array([1, 2, 3, 4]);
  applyLogitBias(logits, bias, [0, 0]);
  assert.deepEqual(Array.from(logits), [1, 2, 3, 4]);
});

test("appraisal is the neutral-centered mean of the token cosines", () => {
  const { table: bias, meta } = table();
  const z = appraiseTokens([1, 2], bias, meta);
  assert.ok(Math.abs(z[0]) < 1e-6, "joy and sadness tokens cancel on joy");
  assert.ok(Math.abs(z[1]) < 1e-6, "joy and sadness tokens cancel on sadness");
  const sad = appraiseTokens([2], bias, meta);
  assert.ok(sad[1] > 5, `sadness token should appraise as sadness, got ${sad[1]}`);
  assert.ok(sad[0] < -5);
});

test("a sadness-shaped sentence projects onto sadness", () => {
  const proto = fitPrototypes(
    ["joy", "sadness"],
    [
      [[1, 0], [1, 0], [1, 0]],
      [[0, 1], [0, 1], [0, 1]],
    ],
    [[0, 0], [0, 0]],
  );
  const z = projectAppraisal([0, 1], proto);
  assert.ok(z[1] > 0.5, `sadness should be high, got ${z[1]}`);
  assert.ok(z[0] < 0, `joy should fall, got ${z[0]}`);
});

test("the binary header round-trips", () => {
  const { table: bias, meta } = table();
  const header = new ArrayBuffer(20);
  const view = new DataView(header);
  view.setUint8(0, "V".charCodeAt(0));
  view.setUint8(1, "B".charCodeAt(0));
  view.setUint8(2, "I".charCodeAt(0));
  view.setUint8(3, "A".charCodeAt(0));
  view.setUint32(4, 1, true);
  view.setUint32(8, bias.vocab, true);
  view.setUint32(12, bias.names.length, true);
  view.setFloat32(16, bias.scale, true);
  const bytes = new Uint8Array(20 + bias.data.length);
  bytes.set(new Uint8Array(header), 0);
  bytes.set(bias.data, 20);
  const parsed = parseBias(bytes.buffer, meta.names);
  assert.equal(parsed.vocab, 4);
  assert.equal(parsed.data[2], 127);
  assert.equal(parsed.data[5], 127);
});
