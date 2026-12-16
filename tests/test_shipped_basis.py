"""The basis shipped for the recommended host loads and is not all-aligned."""

from pathlib import Path

import numpy as np

from vitalis.basis import EmotionBasis
from vitalis.extract import RECOMMENDED_HOST, RECOMMENDED_LAYER

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / "bases" / "Qwen_Qwen2.5-1.5B-Instruct-L16.npz"


def test_shipped_qwen_basis_opposes_some_pairs():
    basis = EmotionBasis.load(PATH)
    assert basis.model_id == RECOMMENDED_HOST
    assert basis.layer == RECOMMENDED_LAYER
    assert basis.hidden_size == 1536
    assert basis.metadata.get("contrast") == "one-vs-rest"
    off = basis.gram.copy()
    np.fill_diagonal(off, 1.0)
    assert off.min() < -0.3
    # Joy and disgust were the most opposed pair on this checkpoint.
    assert basis.gram[basis.index("joy"), basis.index("disgust")] < -0.3
    assert basis.gram[basis.index("sadness"), basis.index("calm")] < -0.3
