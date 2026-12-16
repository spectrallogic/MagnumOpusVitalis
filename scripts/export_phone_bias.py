"""Build the phone's logit-bias tables from a Qwen checkpoint's own embeddings.

Qwen2.5 ties the input embedding to the output head. A direction in that space
is therefore a direction over the vocabulary: the logit of a token moves by how
aligned that token's embedding is with the feeling. This is not a residual-stream
hook. The ONNX graph shipped to the phone does not expose decoder states, so
this table is the intervention the page can actually apply.

One-versus-rest, on bag-of-embeddings of the same probes the Python extractor
uses. The neutral carrier is subtracted so the shared sentence shape does not
become the emotion.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from vitalis.channels import CHANNEL_ORDER
from vitalis.prompts import EMOTION_PROMPTS, NEUTRAL

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "site" / "public" / "bias"

HOSTS = {
    "qwen2.5-1.5b": {
        "model_id": "Qwen/Qwen2.5-1.5B-Instruct",
        "onnx_id": "onnx-community/Qwen2.5-1.5B-Instruct",
        "local": Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    },
    "qwen2.5-0.5b": {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "onnx_id": "onnx-community/Qwen2.5-0.5B-Instruct",
        "local": None,
    },
}

STORY = [
    "Hello.",
    "My closest friend died this morning.",
    "I bought a box of paperclips.",
    "I walked past the park bench we always sat on.",
]


def embedding_matrix(snapshot: Path) -> np.ndarray:
    path = snapshot / "model.safetensors"
    with safe_open(path, framework="pt") as handle:
        keys = list(handle.keys())
        name = "model.embed_tokens.weight"
        if name not in keys:
            raise SystemExit(f"{path} has no {name}. keys include {keys[:8]}")
        weight = handle.get_tensor(name).float().cpu().numpy()
    return weight


def content_ids(tokenizer, text: str) -> list[int]:
    ids = tokenizer(text, add_special_tokens=False).input_ids
    special = set(tokenizer.all_special_ids)
    return [int(i) for i in ids if int(i) not in special]


def sentence_vector(token_unit: np.ndarray, ids: list[int]) -> np.ndarray:
    if not ids:
        return np.zeros(token_unit.shape[1], dtype=np.float32)
    vec = token_unit[ids].mean(axis=0)
    n = np.linalg.norm(vec)
    if n < 1e-8:
        return vec
    return vec / n


def build(slug: str) -> None:
    spec = HOSTS[slug]
    local = spec["local"]
    if local is None:
        from huggingface_hub import snapshot_download

        local = Path(
            snapshot_download(
                spec["model_id"],
                allow_patterns=["*.safetensors", "*.json", "tokenizer*", "merges.txt", "vocab.json"],
            )
        )
    print(f"reading {spec['model_id']} from {local}", flush=True)
    embed = embedding_matrix(local)
    tokenizer = AutoTokenizer.from_pretrained(local, use_fast=True)
    vocab = embed.shape[0]
    if tokenizer.vocab_size > vocab:
        raise SystemExit(f"tokenizer vocab {tokenizer.vocab_size} > embedding rows {vocab}")

    centered = embed - embed.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    token_unit = centered / np.clip(norms, 1e-8, None)

    names = list(CHANNEL_ORDER)
    probes = []
    for name in names:
        vecs = [sentence_vector(token_unit, content_ids(tokenizer, text)) for text in EMOTION_PROMPTS[name]]
        probes.append(np.stack(vecs).mean(axis=0))
    probes = np.stack(probes)
    directions = []
    for i in range(len(names)):
        others = np.delete(probes, i, axis=0).mean(axis=0)
        raw = probes[i] - others
        n = np.linalg.norm(raw)
        directions.append(raw / max(n, 1e-8))
    directions = np.stack(directions).astype(np.float32)
    dots = token_unit @ directions.T
    special = np.array(sorted(set(tokenizer.all_special_ids)), dtype=np.int64)
    special = special[(special >= 0) & (special < vocab)]
    dots[special] = 0

    # Appraisal of a sentence is the mean token cosine, recentered by the
    # neutral carrier, then scaled so a probe of that emotion lands near 1.
    def profile(text: str) -> np.ndarray:
        ids = content_ids(tokenizer, text)
        if not ids:
            return np.zeros(len(names), dtype=np.float32)
        return dots[ids].mean(axis=0).astype(np.float32)

    neutral = np.stack([profile(text) for text in NEUTRAL]).mean(axis=0)

    def centered_profile(text: str) -> np.ndarray:
        return profile(text) - neutral

    own = []
    for i, name in enumerate(names):
        vals = [float(centered_profile(text)[i]) for text in EMOTION_PROMPTS[name]]
        own.append(float(np.median(vals)))
    # One gain for every channel: the smallest probe that still points the right way.
    positive = [v for v in own if v > 1e-4]
    appraisal_gain = float(1.0 / np.median(positive)) if positive else 1.0

    quant = np.clip(np.round(dots * 127.0), -127, 127).astype(np.int8)
    scale = 1.0 / 127.0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    blob = OUT_DIR / f"{slug}.bin"
    header = struct.pack("<4sIII", b"VBIA", 1, vocab, len(names))
    header += struct.pack("<f", scale)
    blob.write_bytes(header + quant.tobytes())

    def show(text: str) -> dict[str, float]:
        z = centered_profile(text) * appraisal_gain
        return {name: round(float(z[i]), 3) for i, name in enumerate(names)}

    tops = {}
    for i, name in enumerate(names):
        order = np.argsort(-dots[:, i])[:8]
        tops[name] = [tokenizer.convert_ids_to_tokens(int(j)) for j in order]

    meta = {
        "slug": slug,
        "model_id": spec["model_id"],
        "onnx_id": spec["onnx_id"],
        "mechanism": "unembedding-logit-bias",
        "names": names,
        "vocab": int(vocab),
        "hidden": int(embed.shape[1]),
        "scale": scale,
        "appraisal_gain": appraisal_gain,
        "probe_median": {name: round(own[i], 4) for i, name in enumerate(names)},
        "neutral": [round(float(v), 4) for v in neutral],
        "story": {text: show(text) for text in STORY},
        "top_tokens": tops,
        "note": (
            "int8 cosine of each token's centered embedding with one-versus-rest "
            "bag-of-embedding directions. Multiply a stored byte by scale to recover "
            "the cosine. Sentence appraisal is (mean token cosine minus the neutral "
            "carrier) times appraisal_gain."
        ),
    }
    (OUT_DIR / f"{slug}.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps({"file": str(blob), "bytes": blob.stat().st_size, "appraisal_gain": appraisal_gain, "story": meta["story"], "tops": tops}, indent=2))


if __name__ == "__main__":
    which = sys.argv[1:] or ["qwen2.5-1.5b", "qwen2.5-0.5b"]
    for slug in which:
        build(slug)
