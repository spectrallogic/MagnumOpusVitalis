"""A planted latent host for the mechanism demo and for tests.

This is not a language model. ``encode`` places text at a known coordinate
using substring rules, which stands in for "the host's hidden state already
carries affect and topic." ``generate`` picks a fixed reply by cosine with
the steering vector, so the overlay's influence on the spoken line is visible
without a download.

Real models go through ``vitalis.hosts.transformers_host``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vitalis.basis import EmotionBasis
from vitalis.mathutil import unit


Rule = tuple[str, dict[str, float], str]


@dataclass
class PlantedHost:
    basis: EmotionBasis
    topics: dict[str, np.ndarray]
    rules: list[Rule]
    replies: list[tuple[str, np.ndarray]]
    model_id: str = "planted-host"
    num_layers: int = 1
    spark_labels: list[str] = field(default_factory=list)
    spark_vectors: np.ndarray | None = None
    last_steer: np.ndarray | None = None

    @property
    def hidden_size(self) -> int:
        return self.basis.hidden_size

    def encode(self, text: str) -> np.ndarray:
        low = text.lower()
        coords = np.zeros(self.basis.k, dtype=np.float64)
        topic = None
        for needle, weights, topic_name in self.rules:
            if needle in low:
                for name, magnitude in weights.items():
                    coords[self.basis.index(name)] = float(magnitude)
                topic = self.topics[topic_name]
                break
        hidden = coords @ self.basis.directions
        if topic is not None:
            hidden = hidden + topic
        return hidden

    def generate(self, messages: list[dict], steer: np.ndarray | None, max_new_tokens: int = 32) -> str:
        """Pick the fixed reply closest to topic(context) + steering.

        The topic is the part of the encoded user turn orthogonal to the
        emotion basis, so a sentence can select "paperclips" versus "friend"
        without already being an emotion. ``steer`` is the overlay. With
        ``steer is None`` the reply follows topic alone — the unsteered control.
        """
        del max_new_tokens
        user = ""
        for message in reversed(messages):
            if message.get("role") == "user":
                user = str(message.get("content", ""))
                break
        context = self.encode(user) if user else np.zeros(self.hidden_size, dtype=np.float64)
        coef, *_ = np.linalg.lstsq(self.basis.directions.T, context, rcond=None)
        topic = context - (coef @ self.basis.directions)
        drive = topic
        if steer is None:
            self.last_steer = None
        else:
            steer = np.asarray(steer, dtype=np.float64).reshape(-1)
            self.last_steer = steer.copy()
            drive = drive + steer
        if float(np.linalg.norm(drive)) < 1e-8:
            return self.replies[0][0]
        direction = unit(drive)
        best_text = self.replies[0][0]
        best_score = -1e9
        for text, vector in self.replies:
            score = float(np.dot(direction, unit(vector)))
            if score > best_score:
                best_score = score
                best_text = text
        return best_text

    def spark_table(self, n: int = 64) -> tuple[np.ndarray, list[str]] | None:
        del n
        if self.spark_vectors is None:
            return None
        return self.spark_vectors, list(self.spark_labels)


def nullspace_topics(
    basis: EmotionBasis,
    names: tuple[str, ...],
    *,
    scale: float = 3.0,
    seed: int = 1,
) -> dict[str, np.ndarray]:
    """Orthonormal topic vectors in the complement of the emotion span."""
    if basis.hidden_size <= basis.k + len(names):
        raise ValueError("hidden size is too small for these topics")
    # Right singular vectors of the direction matrix span the row space.
    # vt rows k: are an orthonormal basis of the orthogonal complement.
    _u, _s, vt = np.linalg.svd(basis.directions, full_matrices=True)
    complement = vt[basis.k :]
    rng = np.random.default_rng(seed)
    # A fixed rotation so topic identity does not depend on SVD sign flips
    # across LAPACK builds: re-orthogonalize a seeded set against the complement.
    raw = rng.normal(size=(len(names), complement.shape[0]))
    coeff, _ = np.linalg.qr(raw.T)
    coeff = coeff[:, : len(names)].T
    topics = {}
    for i, name in enumerate(names):
        topics[name] = scale * (coeff[i] @ complement)
    return topics


def mechanism_world(seed: int = 0) -> PlantedHost:
    """The host behind ``python -m vitalis demo``.

    Rules are ordered: the first matching substring wins. Topic vectors sit
    in the emotion nullspace, so "the bench" can recall a person without the
    sentence itself being a sadness prompt.
    """
    basis = EmotionBasis.orthonormal(
        hidden_size=32,
        seed=seed,
        model_id="mechanism-demo",
        residual_rms=1.0 / np.sqrt(32),
    )
    topic_names = ("friend", "paper", "hello", "weather")
    topics = nullspace_topics(basis, topic_names, scale=3.0, seed=seed + 1)
    rules: list[Rule] = [
        ("died", {"sadness": 2.2, "fear": 1.7, "affection": 0.55}, "friend"),
        ("park bench", {"calm": 0.10}, "friend"),
        ("paperclip", {"calm": 0.06}, "paper"),
        ("weather", {"joy": 0.55, "calm": 0.35}, "weather"),
        ("hello", {"curiosity": 0.22, "calm": 0.12}, "hello"),
    ]
    replies = [
        ("Hello. I'm here.", _mix(basis, topics, curiosity=0.3, calm=0.2, topic="hello")),
        ("You were talking about your friend.", _mix(basis, topics, topic="friend")),
        ("I'm sorry. That is a heavy thing to carry.", _mix(basis, topics, sadness=1.0, affection=0.45, fear=0.25, topic="friend")),
        ("That's a shock. I'm a little afraid with you.", _mix(basis, topics, fear=1.0, sadness=0.35, topic="friend")),
        ("Paperclips. I'll hold that lightly.", _mix(basis, topics, topic="paper")),
        ("The bench. I remember them.", _mix(basis, topics, sadness=0.65, affection=0.7, topic="friend")),
        ("The weather does sound kind.", _mix(basis, topics, joy=0.7, calm=0.4, topic="weather")),
    ]
    rng = np.random.default_rng(seed + 2)
    labels = ["park", "bench", "morning", "paper", "quiet", "friend", "cold", "why", "light", "loss"]
    vectors = []
    for label in labels:
        vec = unit(rng.normal(size=basis.hidden_size))
        if label in {"park", "bench", "friend", "loss"}:
            vec = unit(0.35 * vec + topics["friend"])
        elif label == "paper":
            vec = unit(0.35 * vec + topics["paper"])
        vectors.append(vec)
    return PlantedHost(
        basis=basis,
        topics=topics,
        rules=rules,
        replies=replies,
        spark_labels=labels,
        spark_vectors=np.stack(vectors),
    )


def _mix(basis: EmotionBasis, topics: dict[str, np.ndarray], topic: str | None = None, **weights: float) -> np.ndarray:
    coords = np.zeros(basis.k, dtype=np.float64)
    for name, magnitude in weights.items():
        coords[basis.index(name)] = float(magnitude)
    vector = coords @ basis.directions
    if topic is not None:
        vector = vector + topics[topic]
    return vector
