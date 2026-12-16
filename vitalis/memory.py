"""Episodic traces in the host's latent space, with emotional encoding.

Significance is a scalar made of vector quantities measured at encoding:

    arousal   = ||a||                  momentary emotion magnitude
    novelty   = 1 - max_j cos(k, k_j)  distance from traces already held
    valence   = signed pleasantness, used as |valence|
    relevance = max(0, cos(k, context))
    rehearsals

    sig = w_a arousal + w_n novelty + w_v |valence| + w_r relevance
          + w_h rehearsals

Initial strength grows with significance. The forgetting curve is exponential
(the elementary Ebbinghaus form), and the stability time grows exponentially
with significance up to a cap:

    τ(sig) = min(τ_max, τ_min · exp(λ · sig))
    w(t)   = w0 · exp(-(t - t_ref) / τ)

Retrieval practice restarts the curve from the strength the trace still has,
times a small boost, and lengthens τ. Recall score is

    cosine(query, key) · w(t) · max(ε, 1 + μ · cos(a_now, a_encoded))

so current emotion biases which traces surface, and a surfaced trace can be
handed back to the pressure field as a force — recall re-evokes feeling.

Imagined traces (subconscious blends of two memories) are stored in the same
pool, tagged ``imagined``, with confidence below 1. They are capped at a
fraction of the pool. The overlay can tell them from lived traces; it does
not pretend the subconscious is fooled.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from vitalis.config import VitalisConfig
from vitalis.mathutil import as_vec, cosine, unit


def significance(
    arousal: float,
    novelty: float,
    valence: float,
    relevance: float,
    rehearsals: int,
    config: VitalisConfig,
) -> float:
    return (
        config.arousal_weight * max(0.0, float(arousal))
        + config.novelty_weight * max(0.0, float(novelty))
        + config.valence_weight * abs(float(valence))
        + config.relevance_weight * max(0.0, float(relevance))
        + config.rehearsal_weight * max(0, int(rehearsals))
    )


def stability_seconds(sig: float, config: VitalisConfig) -> float:
    tau = config.tau_min_s * float(np.exp(config.tau_growth * max(0.0, sig)))
    return float(min(config.tau_max_s, tau))


def initial_strength(sig: float, config: VitalisConfig) -> float:
    return float(config.strength_base + config.strength_gain * max(0.0, sig))


def retained_strength(strength0: float, tau: float, age: float) -> float:
    if age <= 0.0:
        return float(strength0)
    if tau <= 1e-8:
        return 0.0
    return float(strength0 * np.exp(-age / tau))


@dataclass
class MemoryTrace:
    id: int
    text: str
    key: np.ndarray
    emotion: np.ndarray
    emotion_latent: np.ndarray
    arousal: float
    valence: float
    novelty: float
    relevance: float
    significance: float
    strength0: float
    tau: float
    t_ref: float
    rehearsals: int = 0
    source: str = "lived"  # "lived" | "imagined"
    confidence: float = 1.0
    faded: bool = False

    def strength_at(self, now: float) -> float:
        return retained_strength(self.strength0, self.tau, now - self.t_ref)


@dataclass
class Recall:
    trace: MemoryTrace
    score: float
    cosine: float
    strength: float

    @property
    def faded(self) -> bool:
        return self.trace.faded


@dataclass
class Forgotten:
    id: int
    text: str
    source: str
    significance: float
    strength: float
    at: float


def _emotion_cosine(now: np.ndarray, then: np.ndarray) -> float:
    """Mood congruence. Near-zero emotion vectors contribute nothing.

    A resting state should not pretend to match or oppose a memory.
    """
    if float(np.linalg.norm(now)) < 0.05 or float(np.linalg.norm(then)) < 0.05:
        return 0.0
    return cosine(now, then)


class MemoryStore:
    def __init__(self, dim: int, config: VitalisConfig | None = None):
        self.dim = int(dim)
        self.config = config or VitalisConfig()
        self.traces: list[MemoryTrace] = []
        self.forgotten: list[Forgotten] = []
        self._next_id = 1

    def strength(self, trace: MemoryTrace, now: float) -> float:
        return trace.strength_at(now)

    def novelty_of(self, key: np.ndarray) -> float:
        if not self.traces:
            return 1.0
        keys = np.stack([tr.key for tr in self.traces])
        return float(1.0 - max(0.0, float(np.max(keys @ key))))

    def encode(
        self,
        *,
        text: str,
        key: np.ndarray,
        emotion: np.ndarray,
        emotion_latent: np.ndarray,
        valence: float,
        now: float,
        relevance: float = 0.0,
        source: str = "lived",
        confidence: float = 1.0,
        sig_scale: float = 1.0,
    ) -> MemoryTrace | None:
        key = unit(as_vec(key, self.dim))
        if float(np.linalg.norm(key)) < 1e-8:
            return None
        if source == "imagined" and self._imagined_full():
            return None
        novelty = self.novelty_of(key)
        # Near-duplicate lived traces are rehearsed instead of piled up.
        if source == "lived" and self.traces:
            keys = np.stack([tr.key for tr in self.traces])
            sims = keys @ key
            j = int(np.argmax(sims))
            if float(sims[j]) >= self.config.consolidate_cosine and self.traces[j].source == "lived":
                kept = self.traces[j]
                self.rehearse(kept, now)
                if len(text) > len(kept.text):
                    kept.text = text
                return kept
        emotion = np.asarray(emotion, dtype=np.float64).reshape(-1).copy()
        latent = np.asarray(emotion_latent, dtype=np.float64).reshape(-1).copy()
        if latent.shape != (self.dim,):
            raise ValueError("emotion_latent width does not match the store")
        arousal = float(np.linalg.norm(emotion))
        sig = sig_scale * significance(
            arousal, novelty, valence, relevance, 0, self.config
        )
        tau = stability_seconds(sig, self.config)
        trace = MemoryTrace(
            id=self._next_id,
            text=text,
            key=key,
            emotion=emotion,
            emotion_latent=latent,
            arousal=arousal,
            valence=float(valence),
            novelty=novelty,
            relevance=float(relevance),
            significance=sig,
            strength0=initial_strength(sig, self.config),
            tau=tau,
            t_ref=float(now),
            rehearsals=0,
            source=source,
            confidence=float(confidence),
        )
        self._next_id += 1
        self.traces.append(trace)
        self._enforce_capacity(now)
        return trace

    def encode_imagined(
        self,
        *,
        text: str,
        key: np.ndarray,
        emotion: np.ndarray,
        emotion_latent: np.ndarray,
        valence: float,
        now: float,
    ) -> MemoryTrace | None:
        return self.encode(
            text=text,
            key=key,
            emotion=emotion,
            emotion_latent=emotion_latent,
            valence=valence,
            now=now,
            relevance=0.0,
            source="imagined",
            confidence=self.config.imagined_confidence,
            sig_scale=self.config.imagined_sig_scale,
        )

    def rehearse(self, trace: MemoryTrace, now: float) -> None:
        now = float(now)
        remaining = trace.strength_at(now)
        trace.rehearsals += 1
        trace.significance = significance(
            trace.arousal,
            trace.novelty,
            trace.valence,
            trace.relevance,
            trace.rehearsals,
            self.config,
        )
        trace.tau = stability_seconds(trace.significance, self.config)
        trace.strength0 = remaining * (1.0 + self.config.rehearsal_boost)
        trace.t_ref = now
        trace.faded = False

    def recall(
        self,
        query: np.ndarray,
        emotion: np.ndarray,
        now: float,
        k: int | None = None,
        min_cosine: float | None = None,
    ) -> list[Recall]:
        k = self.config.recall_k if k is None else int(k)
        min_cosine = self.config.min_recall_cosine if min_cosine is None else float(min_cosine)
        q = unit(query)
        if float(np.linalg.norm(q)) < 1e-8 or k <= 0:
            return []
        emotion = np.asarray(emotion, dtype=np.float64)
        ranked: list[Recall] = []
        for trace in self.traces:
            weight = trace.strength_at(now)
            if weight < self.config.forget_threshold:
                continue
            sim = float(np.dot(q, unit(trace.key)))
            if sim < min_cosine:
                continue
            factor = 1.0 + self.config.mood_congruent * _emotion_cosine(emotion, trace.emotion)
            factor = max(0.05, factor)
            ranked.append(
                Recall(trace=trace, score=sim * weight * factor, cosine=sim, strength=weight)
            )
        ranked.sort(key=lambda item: -item.score)
        return ranked[:k]

    def prune(self, now: float) -> list[Forgotten]:
        """Drop traces whose strength has fallen through the floor.

        Traces between the fade line and the floor stay, marked faded: partial
        forgetting. They can still be recalled, but weakly, because strength
        multiplies the score.
        """
        now = float(now)
        kept: list[MemoryTrace] = []
        dropped: list[Forgotten] = []
        for trace in self.traces:
            weight = trace.strength_at(now)
            if weight < self.config.forget_threshold:
                item = Forgotten(
                    id=trace.id,
                    text=trace.text,
                    source=trace.source,
                    significance=trace.significance,
                    strength=weight,
                    at=now,
                )
                dropped.append(item)
                self.forgotten.append(item)
            else:
                trace.faded = weight < self.config.fade_threshold
                kept.append(trace)
        self.traces = kept
        extra = self._enforce_capacity(now)
        dropped.extend(extra)
        if len(self.forgotten) > 64:
            self.forgotten = self.forgotten[-64:]
        return dropped

    def pool(self, now: float) -> list[MemoryTrace]:
        """Traces the subconscious is allowed to sample."""
        return [
            tr
            for tr in self.traces
            if tr.strength_at(now) >= self.config.forget_threshold
        ]

    def _imagined_full(self) -> bool:
        if not self.traces:
            return False
        n_imagined = sum(1 for tr in self.traces if tr.source == "imagined")
        return (n_imagined / len(self.traces)) >= self.config.max_imagined_fraction

    def _enforce_capacity(self, now: float) -> list[Forgotten]:
        dropped: list[Forgotten] = []
        overflow = len(self.traces) - int(self.config.capacity)
        if overflow <= 0:
            return dropped
        order = sorted(self.traces, key=lambda tr: tr.strength_at(now))
        victims = order[:overflow]
        victim_ids = {tr.id for tr in victims}
        for trace in victims:
            item = Forgotten(
                id=trace.id,
                text=trace.text,
                source=trace.source,
                significance=trace.significance,
                strength=trace.strength_at(now),
                at=now,
            )
            dropped.append(item)
            self.forgotten.append(item)
        self.traces = [tr for tr in self.traces if tr.id not in victim_ids]
        return dropped
