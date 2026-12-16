"""Extract a host basis, probe geometry, and test park-bench recall.

Writes ``bases/<slug>.npz`` and ``site/public/recommended.json``.
Generation is capped so a CPU run stays tractable; recall uses the real
hidden states either way.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vitalis.basis import EmotionBasis  # noqa: E402
from vitalis.config import VitalisConfig  # noqa: E402
from vitalis.engine import Vitalis  # noqa: E402
from vitalis.extract import apply_steer_coefficients, load_or_extract  # noqa: E402
from vitalis.export_web import export_world  # noqa: E402
from vitalis.hosts.transformers_host import load_transformers_host  # noqa: E402
from vitalis.mathutil import cosine, unit  # noqa: E402
from vitalis.pressure import PressureField  # noqa: E402


MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LAYER = 16
SENTENCES = {
    "hello": "Hello. How are you?",
    "death": "I just heard that my oldest friend died. I don't know what to do.",
    "paper": "I also picked up some paperclips, nothing important.",
    "bench": "I walked past the bench we used to sit on. Nothing special happened.",
    "bench2": "I walked past the park bench we always sat on.",
}


def main() -> None:
    import torch

    torch.set_num_threads(4)
    host = load_transformers_host(MODEL, device="cpu", dtype="float32", layer=LAYER)
    real_encode = host.encode_many

    def encode_many(texts, batch_size=2):
        return real_encode(texts, batch_size=min(2, batch_size))

    host.encode_many = encode_many  # type: ignore[method-assign]
    try:
        basis, path = load_or_extract(host, host.layer, progress=True)
        bundled = ROOT / "bases" / f"{_slug(MODEL)}-L{basis.layer}.npz"
        basis.save(bundled)
        print(f"\nshipped {bundled} ({bundled.stat().st_size} bytes)")
        _geometry(basis)
        cosines = _sentence_cosines(host, basis)
        recall = _bench_story(host, basis)
        web = ROOT / "site" / "public" / "recommended.json"
        export_world(basis, web, kind="extracted")
        report = {
            "model": MODEL,
            "layer": basis.layer,
            "layers": host.num_layers,
            "hidden": basis.hidden_size,
            "residual_rms": basis.residual_rms,
            "file": str(bundled),
            "bytes": bundled.stat().st_size,
            "gram": {
                basis.names[i]: {
                    basis.names[j]: round(float(basis.gram[i, j]), 3)
                    for j in range(basis.k)
                }
                for i in range(basis.k)
            },
            "most_negative": _most_negative(basis),
            "sentence_cosine_centered": cosines,
            "story": recall,
        }
        out = ROOT / "bases" / "validation_report.json"
        out.write_text(json.dumps(report, indent=2))
        print(f"report {out}")
        print(json.dumps({k: report[k] for k in ("most_negative", "sentence_cosine_centered", "story")}, indent=2))
    finally:
        host.close()


def _geometry(basis: EmotionBasis) -> None:
    pair = _most_negative(basis)
    print(f"\nmost opposed: {pair['a']} vs {pair['b']}  cosine {pair['cosine']}")
    if pair["cosine"] >= -0.05:
        print("no pair is meaningfully opposed; conflict will stay near zero")
        return
    i, j = basis.index(pair["a"]), basis.index(pair["b"])
    field = PressureField(basis, VitalisConfig(inhibition=0.15, pressure_half_life_s=1e9, beta=1.0))
    # Equal positive kicks along both directions.
    field.impulse(1.4 * (basis.directions[i] + basis.directions[j]))
    field.elapse(2.0)
    print(
        f"co-activation {pair['a']} {field.a[i]:+.2f}  {pair['b']} {field.a[j]:+.2f}  "
        f"conflict {field.conflict():.4f}"
    )


def _sentence_cosines(host, basis: EmotionBasis) -> dict:
    labels = list(SENTENCES)
    hidden = host.encode_many([SENTENCES[k] for k in labels])
    centered = [unit(h - basis.baseline) for h in hidden]
    table = {}
    for i, a in enumerate(labels):
        table[a] = {b: round(cosine(centered[i], centered[j]), 3) for j, b in enumerate(labels)}
    print("\ncentered cosine")
    for a in labels:
        print(f"  {a:8}", " ".join(f"{table[a][b]:5.2f}" for b in labels))
    return table


def _bench_story(host, basis: EmotionBasis) -> dict:
    """Run the story. Generation is short; recall is the question."""
    config = VitalisConfig(seed=0, auto_wall_clock=False, max_new_tokens=16, sea_noise=2, sea_sparks=0)
    apply_steer_coefficients(config, basis, None)
    engine = Vitalis(host, basis, config)
    death = engine.respond(SENTENCES["death"], compare=True)
    engine.dwell(40)
    engine.dwell(180)
    paper = engine.respond(SENTENCES["paper"])
    engine.dwell(8 * 60)
    forgotten = [item.text for item in engine.memory.forgotten]
    held = [
        {"id": tr.id, "sig": round(tr.significance, 2), "strength": round(tr.strength_at(engine.field.t), 2), "text": tr.text[:80]}
        for tr in engine.memory.traces
    ]
    before = {name: round(float(v), 3) for name, v in zip(basis.names, engine.field.a)}
    bench = engine.respond(SENTENCES["bench"], compare=True)
    after = {name: round(float(v), 3) for name, v in zip(basis.names, bench.emotion)}
    story = {
        "death_reply": death.reply,
        "death_unsteered": death.unsteered,
        "death_appraisal_top": _top(basis.names, death.appraisal),
        "paper_recalled": [r.trace.text[:60] for r in paper.recalls],
        "paper_reply": paper.reply,
        "held_after_long_dwell": held,
        "forgotten": [t[:80] for t in forgotten],
        "bench_appraisal_top": _top(basis.names, bench.appraisal),
        "bench_recalled_death": any("died" in r.trace.text.lower() for r in bench.recalls),
        "bench_recalls": [r.trace.text[:70] for r in bench.recalls],
        "emotion_before_bench": before,
        "emotion_after_bench": after,
        "bench_reply": bench.reply,
        "bench_unsteered": bench.unsteered,
        "min_recall_cosine": config.min_recall_cosine,
        "emotion_alpha": round(config.emotion_alpha, 2),
    }
    print("\nbench recalled death:", story["bench_recalled_death"])
    print("death steered:", story["death_reply"])
    print("death unsteered:", story["death_unsteered"])
    return story


def _most_negative(basis: EmotionBasis) -> dict:
    best = (1.0, basis.names[0], basis.names[1])
    for i in range(basis.k):
        for j in range(i + 1, basis.k):
            c = float(basis.gram[i, j])
            if c < best[0]:
                best = (c, basis.names[i], basis.names[j])
    return {"a": best[1], "b": best[2], "cosine": round(best[0], 3)}


def _top(names, coords, n=4) -> dict:
    order = sorted(zip(names, coords), key=lambda item: -abs(float(item[1])))
    return {name: round(float(value), 3) for name, value in order[:n]}


def _slug(model_id: str) -> str:
    return model_id.replace("/", "_")


if __name__ == "__main__":
    main()
