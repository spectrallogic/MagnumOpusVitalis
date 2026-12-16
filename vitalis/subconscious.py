"""Layered subconscious, adapted from the previous engine's stack.

The earlier ``SubconsciousStack`` ran four filters on a flow clock:

  L0  sea        noise, memory traces, token sparks, biased by emotion
  L1  associative  keep what resonates with the current hidden state
  L2  relational   re-weight by emotion and by what has been changing,
                   and sometimes promote a low-resonance candidate
  L3  emergent    blend the top two if they agree, and emit one thought

This module keeps that shape and drops the thread, the neuromodulator
names, and the pretense that a false memory is indistinguishable from a
lived one. Imagination is tagged. Randomness is an explicit set of
variables: how many noise vectors, how hard emotion biases the sea, the
softmax temperature, and the surprise charge rate.

A thought is a vector in the host latent space plus a short gloss. The
engine adds a fraction of it to the residual stream and a smaller fraction
to the pressure field, so a background association can color the next
reply and, faintly, the feeling.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vitalis.config import VitalisConfig
from vitalis.mathutil import softmax, unit
from vitalis.memory import MemoryTrace


@dataclass
class Candidate:
    vector: np.ndarray
    source: str
    gloss: str
    confidence: float = 1.0
    trace_id: int | None = None


@dataclass
class Thought:
    vector: np.ndarray
    source: str
    gloss: str
    salience: float
    surprise: bool
    blended: bool
    score: float
    parent_sources: tuple[str, str] | None = None
    parent_glosses: tuple[str, str] | None = None
    parent_vectors: tuple[np.ndarray, np.ndarray] | None = None
    parent_ids: tuple[int | None, int | None] | None = None

    @classmethod
    def quiet(cls, dim: int) -> "Thought":
        return cls(
            vector=np.zeros(dim, dtype=np.float64),
            source="none",
            gloss="(quiet)",
            salience=0.0,
            surprise=False,
            blended=False,
            score=0.0,
        )


@dataclass
class Subconscious:
    dim: int
    config: VitalisConfig = field(default_factory=VitalisConfig)
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    charge: float = 0.0
    steps: int = 0

    def step(
        self,
        *,
        context: np.ndarray,
        emotion_vector: np.ndarray,
        mood_vector: np.ndarray,
        velocity: np.ndarray,
        memories: list[MemoryTrace],
        embeddings: np.ndarray | None,
        spark_labels: list[str] | None,
        conflict: float,
        dt: float,
    ) -> Thought:
        cfg = self.config
        sea = self._sea(emotion_vector, memories, embeddings, spark_labels)
        self.steps += 1
        if not sea:
            return Thought.quiet(self.dim)

        associative = self._associative(sea, context, emotion_vector)
        relational, surprise = self._relational(
            associative, emotion_vector, mood_vector, velocity, conflict, dt
        )
        return self._emergent(relational, surprise)

    # ------------------------------------------------------------------
    # L0
    # ------------------------------------------------------------------
    def _sea(
        self,
        emotion_vector: np.ndarray,
        memories: list[MemoryTrace],
        embeddings: np.ndarray | None,
        spark_labels: list[str] | None,
    ) -> list[Candidate]:
        cfg = self.config
        bias = unit(emotion_vector)
        out: list[Candidate] = []
        for _ in range(cfg.sea_noise):
            vec = self.rng.normal(size=self.dim)
            vec = unit(vec)
            if float(np.linalg.norm(bias)) > 0:
                vec = unit(vec + cfg.noise_emotion_bias * bias)
            out.append(Candidate(vector=vec, source="noise", gloss="flicker"))

        if memories and cfg.sea_memory > 0:
            weights = np.array(
                [_memory_weight(tr, bias, cfg) for tr in memories], dtype=np.float64
            )
            weights = np.maximum(weights, 1e-8)
            weights = weights / weights.sum()
            take = min(cfg.sea_memory, len(memories))
            picks = self.rng.choice(len(memories), size=take, replace=False, p=weights)
            for index in np.atleast_1d(picks):
                tr = memories[int(index)]
                gloss = tr.text.replace("\n", " ")
                if len(gloss) > 72:
                    gloss = gloss[:69] + "..."
                out.append(
                    Candidate(
                        vector=unit(tr.key),
                        source="memory",
                        gloss=gloss,
                        confidence=tr.confidence,
                        trace_id=tr.id,
                    )
                )

        if embeddings is not None and cfg.sea_sparks > 0 and len(embeddings) > 0:
            out.extend(self._sparks(embeddings, spark_labels or [], bias))
        return out

    def _sparks(
        self,
        embeddings: np.ndarray,
        labels: list[str],
        bias: np.ndarray,
    ) -> list[Candidate]:
        cfg = self.config
        n = embeddings.shape[0]
        pool = min(cfg.spark_pool, n)
        ids = self.rng.choice(n, size=pool, replace=False)
        rows = embeddings[ids]
        if float(np.linalg.norm(bias)) > 0:
            scores = rows @ bias
            probs = softmax(scores, cfg.sample_temperature)
        else:
            probs = np.full(pool, 1.0 / pool)
        take = min(cfg.sea_sparks, pool)
        picks = self.rng.choice(pool, size=take, replace=False, p=probs)
        found: list[Candidate] = []
        for local in np.atleast_1d(picks):
            row = int(local)
            label = labels[int(ids[row])] if int(ids[row]) < len(labels) else "spark"
            label = " ".join(label.split()) or "spark"
            found.append(
                Candidate(vector=unit(rows[row]), source="spark", gloss=label[:24])
            )
        return found

    # ------------------------------------------------------------------
    # L1
    # ------------------------------------------------------------------
    def _associative(
        self,
        sea: list[Candidate],
        context: np.ndarray,
        emotion_vector: np.ndarray,
    ) -> list[tuple[Candidate, float]]:
        anchor = context
        if float(np.linalg.norm(anchor)) < 1e-6:
            anchor = emotion_vector
        if float(np.linalg.norm(anchor)) < 1e-6:
            order = self.rng.permutation(len(sea))[: self.config.l1_keep]
            return [(sea[int(i)], 0.0) for i in order]
        anchor_u = unit(anchor)
        scored = [(cand, float(np.dot(unit(cand.vector), anchor_u))) for cand in sea]
        scored.sort(key=lambda item: -item[1])
        return scored[: self.config.l1_keep]

    # ------------------------------------------------------------------
    # L2
    # ------------------------------------------------------------------
    def _relational(
        self,
        associative: list[tuple[Candidate, float]],
        emotion_vector: np.ndarray,
        mood_vector: np.ndarray,
        velocity: np.ndarray,
        conflict: float,
        dt: float,
    ) -> tuple[list[tuple[Candidate, float]], bool]:
        if not associative:
            return [], False
        emo = unit(emotion_vector)
        mind = velocity if float(np.linalg.norm(velocity)) > 1e-6 else mood_vector
        mind_u = unit(mind)
        rescored: list[tuple[Candidate, float]] = []
        for cand, assoc in associative:
            vec = unit(cand.vector)
            score = 0.50 * assoc
            if float(np.linalg.norm(emo)) > 0:
                score += 0.30 * float(np.dot(vec, emo))
            if float(np.linalg.norm(mind_u)) > 0:
                score += 0.20 * float(np.dot(vec, mind_u))
            rescored.append((cand, score))
        rescored.sort(key=lambda item: -item[1])

        cfg = self.config
        jitter = 1.0
        if cfg.surprise_jitter > 0:
            span = cfg.surprise_jitter
            jitter = float(self.rng.uniform(1.0 - span, 1.0 + span))
        self.charge += (
            cfg.surprise_rate
            * max(0.0, float(dt))
            * (1.0 + cfg.conflict_surprise_gain * max(0.0, float(conflict)))
            * jitter
        )
        surprise = False
        if self.charge >= 1.0 and len(rescored) > cfg.l2_keep:
            self.charge = 0.0
            surprise = True
            lower = rescored[len(rescored) // 2 :]
            pick = lower[int(self.rng.integers(0, len(lower)))]
            top = rescored[: cfg.l2_keep - 1]
            top.append((pick[0], pick[1] + 1.0))
            top.sort(key=lambda item: -item[1])
            return top, True
        return rescored[: cfg.l2_keep], surprise

    # ------------------------------------------------------------------
    # L3
    # ------------------------------------------------------------------
    def _emergent(
        self,
        relational: list[tuple[Candidate, float]],
        surprise: bool,
    ) -> Thought:
        if not relational:
            return Thought.quiet(self.dim)
        first, s1 = relational[0]
        blended = False
        parent_sources = None
        parent_glosses = None
        parent_vectors = None
        parent_ids = None
        chosen_vec = unit(first.vector)
        source = first.source
        gloss = first.gloss
        score = s1
        if len(relational) >= 2 and abs(s1) > 1e-6:
            second, s2 = relational[1]
            if (s1 - s2) / abs(s1) < self.config.blend_margin:
                v1 = unit(first.vector)
                v2 = unit(second.vector)
                chosen_vec = unit(v1 + v2)
                source = f"{first.source}+{second.source}"
                gloss = f"{first.gloss} ~ {second.gloss}"
                blended = True
                parent_sources = (first.source, second.source)
                parent_glosses = (first.gloss, second.gloss)
                parent_vectors = (v1, v2)
                parent_ids = (first.trace_id, second.trace_id)
                score = 0.5 * (s1 + s2)
        salience = float(np.clip(score, 0.0, 1.0))
        if surprise:
            salience = max(salience, 0.35)
        return Thought(
            vector=chosen_vec if float(np.linalg.norm(chosen_vec)) > 0 else unit(first.vector),
            source=source,
            gloss=gloss,
            salience=salience,
            surprise=surprise,
            blended=blended,
            score=float(score),
            parent_sources=parent_sources,
            parent_glosses=parent_glosses,
            parent_vectors=parent_vectors,
            parent_ids=parent_ids,
        )


def _memory_weight(trace: MemoryTrace, bias: np.ndarray, config: VitalisConfig) -> float:
    """Weight by strength at ``t_ref``.

    The engine passes ``samples_from_pool`` copies, which set ``strength0``
    and ``t_ref`` so this reads the decayed strength without touching the store.
    """
    weight = max(trace.strength_at(trace.t_ref), 1e-6) * max(trace.confidence, 0.05)
    if float(np.linalg.norm(bias)) > 0.0:
        weight *= float(np.exp(config.emotion_sample_bias * float(np.dot(unit(trace.key), bias))))
    return weight


def samples_from_pool(traces: list[MemoryTrace], now: float) -> list[MemoryTrace]:
    """Shallow copies whose strength0 is the strength at ``now``.

    Sampling then uses ``strength_at(t_ref)`` and sees the decayed value,
    without mutating the store.
    """
    from copy import copy

    out: list[MemoryTrace] = []
    for trace in traces:
        view = copy(trace)
        view.strength0 = trace.strength_at(now)
        view.t_ref = now
        out.append(view)
    return out
