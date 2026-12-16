"""Write the JSON world the phone page runs.

The file carries the basis (directions, Gram matrix, scales) plus the planted
sentence rules, topic vectors, and reply head. On an extracted basis the
geometry is the host model's. The rules are still a stand-in for a forward
pass: a browser cannot add a vector inside a transformer block.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vitalis.basis import EmotionBasis
from vitalis.channels import timing_for
from vitalis.hosts.planted import _mix, mechanism_world, nullspace_topics


def export_world(basis: EmotionBasis, path: str | Path, *, kind: str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "mechanism":
        host = mechanism_world(seed=0)
        basis = host.basis
        topics = host.topics
        rules = host.rules
        replies = host.replies
        spark_labels = host.spark_labels
        spark_vectors = host.spark_vectors
    else:
        # The phone does not see the model's hidden states, so the neutral
        # baseline and the extraction scales (which are in activation units)
        # would swamp the planted sentence vectors. Keep the directions.
        basis = EmotionBasis(
            names=basis.names,
            directions=basis.directions.copy(),
            projection_scale=np.ones(len(basis.names)),
            baseline=np.zeros(basis.hidden_size),
            residual_rms=float(1.0 / np.sqrt(basis.hidden_size)),
            layer=basis.layer,
            model_id=basis.model_id,
            valence_direction=None if basis.valence_direction is None else basis.valence_direction.copy(),
            metadata={"phone_geometry": True},
        )
        topic_names = ("friend", "paper", "hello", "weather")
        topics = nullspace_topics(basis, topic_names, scale=3.0, seed=1)
        rules = _rules()
        replies = _replies(basis, topics)
        spark_labels, spark_vectors = _sparks(basis, topics)
    payload = {
        "kind": kind,
        "model_id": basis.model_id,
        "layer": int(basis.layer),
        "hidden_size": int(basis.hidden_size),
        "names": list(basis.names),
        "onset": [timing_for(n).onset_s for n in basis.names],
        "decay": [timing_for(n).decay_s for n in basis.names],
        "valence_prior": [timing_for(n).valence_prior for n in basis.names],
        "gram": np.round(basis.gram, 5).tolist(),
        "directions": basis.directions.reshape(-1).round(6).tolist(),
        "projection_scale": basis.projection_scale.round(6).tolist(),
        "baseline": basis.baseline.reshape(-1).round(6).tolist(),
        "residual_rms": float(basis.residual_rms),
        "valence": None
        if basis.valence_direction is None
        else basis.valence_direction.reshape(-1).round(6).tolist(),
        "topics": {name: vec.reshape(-1).round(6).tolist() for name, vec in topics.items()},
        "rules": [
            {"needle": needle, "weights": weights, "topic": topic}
            for needle, weights, topic in rules
        ],
        "replies": [
            {"text": text, "vector": np.asarray(vector).reshape(-1).round(6).tolist()}
            for text, vector in replies
        ],
        "sparks": {
            "labels": list(spark_labels),
            "vectors": np.asarray(spark_vectors).reshape(-1).round(6).tolist()
            if spark_vectors is not None
            else [],
        },
        "mouth": (
            "Fixed replies scored by cosine with topic plus the steering vector. "
            "Not sampled from the host model."
        ),
        "min_off_diagonal": _min_off(basis.gram),
    }
    path.write_text(json.dumps(payload, separators=(",", ":")))
    return path


def _min_off(gram: np.ndarray) -> float:
    mask = ~np.eye(gram.shape[0], dtype=bool)
    if not mask.any():
        return 1.0
    return float(np.min(gram[mask]))


def _rules():
    return [
        ("died", {"sadness": 2.2, "fear": 1.7, "affection": 0.55}, "friend"),
        ("park bench", {"calm": 0.10}, "friend"),
        ("paperclip", {"calm": 0.06}, "paper"),
        ("weather", {"joy": 0.55, "calm": 0.35}, "weather"),
        ("hello", {"curiosity": 0.22, "calm": 0.12}, "hello"),
    ]


def _replies(basis: EmotionBasis, topics: dict):
    return [
        ("Hello. I'm here.", _mix(basis, topics, curiosity=0.3, calm=0.2, topic="hello")),
        ("You were talking about your friend.", _mix(basis, topics, topic="friend")),
        (
            "I'm sorry. That is a heavy thing to carry.",
            _mix(basis, topics, sadness=1.0, affection=0.45, fear=0.25, topic="friend"),
        ),
        (
            "That's a shock. I'm a little afraid with you.",
            _mix(basis, topics, fear=1.0, sadness=0.35, topic="friend"),
        ),
        ("Paperclips. I'll hold that lightly.", _mix(basis, topics, topic="paper")),
        (
            "The bench. I remember them.",
            _mix(basis, topics, sadness=0.65, affection=0.7, topic="friend"),
        ),
        ("The weather does sound kind.", _mix(basis, topics, joy=0.7, calm=0.4, topic="weather")),
    ]


def _sparks(basis: EmotionBasis, topics: dict):
    rng = np.random.default_rng(2)
    labels = ["park", "bench", "morning", "paper", "quiet", "friend", "cold", "why", "light", "loss"]
    vectors = []
    for label in labels:
        vec = rng.normal(size=basis.hidden_size)
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        if label in {"park", "bench", "friend", "loss"}:
            vec = vec * 0.35 + topics["friend"]
        elif label == "paper":
            vec = vec * 0.35 + topics["paper"]
        vec = vec / (np.linalg.norm(vec) + 1e-8)
        vectors.append(vec)
    return labels, np.stack(vectors)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = root / "site" / "public" / "mechanism.json"
    export_world(EmotionBasis.orthonormal(hidden_size=32, seed=0, model_id="mechanism-demo"), out, kind="mechanism")
    print(out, out.stat().st_size)


if __name__ == "__main__":
    main()
