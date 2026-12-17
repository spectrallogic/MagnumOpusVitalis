import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { SELECTABLE_MODELS, biasUrl, resolveSiteRoot, tableSlug } from "./biasLocate.ts";
import { parseBias, type BiasMeta } from "./steer.ts";

const PAGE = "https://spectrallogic.github.io/MagnumOpusVitalis/";
const WORKER = "https://spectrallogic.github.io/MagnumOpusVitalis/assets/llm.worker-abc.js";

test("a relative base is resolved from the page, not the worker's assets folder", () => {
  const root = resolveSiteRoot("./", WORKER);
  assert.equal(root, PAGE);
  const url = biasUrl(root, "qwen2.5-0.5b", "json");
  assert.equal(url, `${PAGE}bias/qwen2.5-0.5b.json`);
  assert.notEqual(new URL("./bias/qwen2.5-0.5b.json", WORKER).href, url);
});

test("an absolute site root is used as given", () => {
  const root = resolveSiteRoot(PAGE, WORKER);
  assert.equal(biasUrl(root, "qwen2.5-1.5b", "bin"), `${PAGE}bias/qwen2.5-1.5b.bin`);
});

test("every selectable checkpoint resolves to a table that parses", () => {
  const seen = new Map<string, { vocab: number; bytes: Buffer }>();
  for (const choice of SELECTABLE_MODELS) {
    const slug = tableSlug(choice.slug);
    const meta = JSON.parse(readFileSync(new URL(`../public/bias/${slug}.json`, import.meta.url), "utf8")) as BiasMeta;
    const bin = readFileSync(new URL(`../public/bias/${slug}.bin`, import.meta.url));
    const table = parseBias(bin, meta.names);
    assert.equal(meta.slug, slug);
    assert.equal(table.vocab, meta.vocab);
    assert.equal(table.vocab, 151936);
    assert.equal(table.names.length, 9);
    assert.equal(table.data.length, table.vocab * table.names.length);
    assert.equal(bin.subarray(0, 4).toString(), "VBIA");
    seen.set(slug, { vocab: table.vocab, bytes: bin });
  }
  const small = seen.get("qwen2.5-0.5b");
  const large = seen.get("qwen2.5-1.5b");
  assert.ok(small && large);
  assert.equal(small.vocab, large.vocab);
  assert.equal(small.bytes.equals(large.bytes), false);
});
