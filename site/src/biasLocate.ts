/**
 * Where the phone finds a logit table.
 *
 * The tables live at the site root (`bias/<slug>.json`), next to index.html.
 * The model worker is bundled under `assets/`, so a relative fetch from the
 * worker looks in `assets/bias/` and 404s. Resolve against the page URL.
 *
 * Qwen2.5-0.5B and 1.5B share a vocab (151,936) and a tokenizer, but not an
 * embedding. The cosine table is the centered embedding of that checkpoint,
 * so each slug has its own file. q4 and q4f16 of one slug share a table:
 * quantization does not change the tied embedding the table was built from.
 */

export const SELECTABLE_MODELS = [
  { slug: "qwen2.5-1.5b", dtype: "q4f16", device: "webgpu" },
  { slug: "qwen2.5-0.5b", dtype: "q4f16", device: "webgpu" },
  { slug: "qwen2.5-0.5b", dtype: "q4", device: "wasm" },
] as const;

export type ModelSlug = (typeof SELECTABLE_MODELS)[number]["slug"];

/** The table a selectable checkpoint uses. Both 0.5B dtypes share one file. */
export function tableSlug(slug: string): ModelSlug {
  if (slug === "qwen2.5-1.5b" || slug === "qwen2.5-0.5b") return slug;
  throw new Error(`No logit table is registered for ${slug}.`);
}

export function workerToPage(workerHref: string): string {
  return workerHref.replace(/\/assets\/[^/?#]+(?:[?#].*)?$/, "/");
}

/** Site root, with a trailing slash, resolved from the page rather than the worker. */
export function resolveSiteRoot(base: string, fromHref: string): string {
  const page = /\/assets\/[^/?#]+$/.test(new URL(fromHref).pathname) ? workerToPage(fromHref) : fromHref;
  const withSlash = base.endsWith("/") ? base : `${base}/`;
  return new URL(withSlash, page).href;
}

export function biasUrl(root: string, slug: string, ext: "json" | "bin"): string {
  const base = root.endsWith("/") ? root : `${root}/`;
  return new URL(`bias/${tableSlug(slug)}.${ext}`, base).href;
}
