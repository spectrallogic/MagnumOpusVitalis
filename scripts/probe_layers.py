"""One forward per prompt, every block captured. Looks for a layer where
emotion directions are not all positively aligned, and where the bench
sentence sits nearer the death sentence than a paperclip sentence does.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vitalis.hosts.transformers_host import load_transformers_host  # noqa: E402
from vitalis.mathutil import unit  # noqa: E402
from vitalis.prompts import NEUTRAL, catalog  # noqa: E402
from vitalis.steering import find_transformer_blocks  # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"


def main() -> None:
    torch.set_num_threads(4)
    host = load_transformers_host(MODEL, device="cpu", dtype="float32")
    blocks = find_transformer_blocks(host.model)
    n = len(blocks)
    # Two prompts each keeps this to a couple of minutes.
    texts = []
    groups = []
    for prompt in NEUTRAL[:2]:
        texts.append(prompt)
        groups.append("neutral")
    for name, prompts in catalog().items():
        for prompt in prompts[:2]:
            texts.append(prompt)
            groups.append(name)
    story = {
        "death": "I just heard that my oldest friend died. I don't know what to do.",
        "paper": "I also picked up some paperclips, nothing important.",
        "bench": "I walked past the bench we used to sit on. Nothing special happened.",
        "bench2": "I walked past the park bench we always sat on.",
    }
    for key, text in story.items():
        texts.append(text)
        groups.append(key)

    captured: dict[int, list] = {i: [] for i in range(n)}

    def make(i):
        def hook(module, args, output):
            hidden = output if isinstance(output, torch.Tensor) else output[0]
            captured[i].append(hidden.detach())
        return hook

    handles = [blocks[i].register_forward_hook(make(i)) for i in range(n)]
    try:
        host.encode_many(texts, batch_size=1)
    finally:
        for handle in handles:
            handle.remove()
    # encode_many may call the model once per batch. With batch 1, one row each.
    print(f"layers {n}  prompts {len(texts)}  captured0 {len(captured[0])}")
    # If batching concatenated, each entry is (1, seq, d) or the list length is n_prompts.
    layers_of_interest = [4, 8, 12, 16, 17, 20, 22, 24, 26, n - 1]
    for layer in layers_of_interest:
        rows = _last_rows(captured[layer], host, texts)
        if rows is None:
            print(f"L{layer}: could not align captures ({len(captured[layer])})")
            continue
        _report(layer, rows, groups)
    host.close()


def _last_rows(chunks, host, texts):
    # Each forward in encode_many(batch=1) appends one tensor (1, seq, d).
    if len(chunks) != len(texts):
        return None
    rows = []
    for hidden in chunks:
        h = hidden[0, -1].float().cpu().numpy()
        rows.append(h)
    return np.stack(rows)


def _report(layer: int, rows: np.ndarray, groups: list[str]) -> None:
    means = {}
    for name in set(groups):
        idx = [i for i, g in enumerate(groups) if g == name]
        means[name] = rows[idx].mean(0)
    neutral = means["neutral"]
    dirs = {}
    for name in ("joy", "sadness", "anger", "fear", "calm", "curiosity", "affection", "disgust", "surprise"):
        raw = means[name] - neutral
        dirs[name] = unit(raw)
    # one-vs-rest
    ovr = {}
    emo_names = list(dirs)
    for name in emo_names:
        others = np.mean([means[n] for n in emo_names if n != name], axis=0)
        ovr[name] = unit(means[name] - others)

    def min_cos(table):
        best = (1.0, "", "")
        for i, a in enumerate(emo_names):
            for b in emo_names[i + 1 :]:
                c = float(np.dot(table[a], table[b]))
                if c < best[0]:
                    best = (c, a, b)
        return best

    base = means["neutral"]
    centered = {k: unit(means[k] - base) for k in ("death", "paper", "bench", "bench2")}
    # means of single prompts: story groups have one row, means[k] is that row
    death = unit(rows[groups.index("death")] - base)
    def cos_to_death(key):
        v = unit(rows[groups.index(key)] - base)
        return float(np.dot(death, v))

    a = min_cos(dirs)
    b = min_cos(ovr)
    print(
        f"L{layer:02d}  neutral-contrast min {a[1]}/{a[2]} {a[0]:+.2f}   "
        f"one-vs-rest min {b[1]}/{b[2]} {b[0]:+.2f}   "
        f"death·paper {cos_to_death('paper'):+.2f}  death·bench {cos_to_death('bench'):+.2f}  "
        f"death·bench2 {cos_to_death('bench2'):+.2f}"
    )


if __name__ == "__main__":
    main()
