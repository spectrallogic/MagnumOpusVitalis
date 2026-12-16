"""Re-run only the conversation against the shipped layer-16 basis."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.validate_host import MODEL, _bench_story  # noqa: E402
from vitalis.basis import EmotionBasis  # noqa: E402
from vitalis.hosts.transformers_host import load_transformers_host  # noqa: E402

def main() -> None:
    torch.set_num_threads(4)
    basis = EmotionBasis.load(ROOT / "bases" / "Qwen_Qwen2.5-1.5B-Instruct-L16.npz")
    host = load_transformers_host(MODEL, device="cpu", dtype="float32", layer=basis.layer)
    try:
        story = _bench_story(host, basis)
        print("RECALLED", story["bench_recalled_death"])
        print("APPRAISAL", story["bench_appraisal_top"])
        print("BEFORE", story["emotion_before_bench"])
        print("AFTER", story["emotion_after_bench"])
        print("STEERED", story["bench_reply"])
        print("UNSTEERED", story["bench_unsteered"])
        print("DEATH", story["death_appraisal_top"])
        print("HELD", story["held_after_long_dwell"])
        print("FORGOT", story["forgotten"])
    finally:
        host.close()

if __name__ == "__main__":
    main()
