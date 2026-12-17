"""Alan's layered subconscious, with emotion running through every layer.

The conscious model is the frozen language model. Under it, one add-on:

1. Substrate. Memories, a seeded noise source, and relationship nodes.
   All three persist across turns. Memories and links carry the emotion
   latent from encoding and decay by salience (the memory curve).
2. Futures. Pieces of the substrate are mixed into several candidate
   thoughts. Emotional pressure biases which pieces are drawn and how
   much noise is added. The noise is what makes a future differ from a
   retrieval.
3. Filters. Survivors only. Accuracy (how much of the candidate is a
   stored trace rather than noise), benefit, risk, then affect. Benefit
   and risk are heuristics; the docstring on each says so. Affect is the
   cosine with the current emotion latent, which the pressure field
   produced from the host's hidden state.
4. Surfacing. The strongest one or two thoughts are what the conscious
   model can be steered by. The pruned rows stay on the bubble trace for
   the UI. They are not written into the prompt.

The surprise charge from the previous stack is still here. It lives in
the futures layer: when it reaches 1, a lower-ranked candidate is
promoted and the charge has to rebuild. That is the deliberate
odd-one-out, not a second system.

A thought is a vector in the host latent space plus a short gloss taken
from the pieces that formed it (memory text, a link label, a token).
The gloss is not inner speech.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vitalis.config import VitalisConfig
from vitalis.mathutil import softmax, unit
from vitalis.memory import MemoryTrace
from vitalis.relations import AliveRelation


@dataclass
class Candidate:
    vector: np.ndarray
    source: str
    gloss: str
    confidence: float = 1.0
    trace_id: int | None = None
    relation_ids: tuple[int, ...] = ()
    memory_ids: tuple[int, ...] = ()


@dataclass
class BubbleRow:
    gloss: str
    source: str
    benefit: float
    risk: float
    accuracy: float
    affect: float
    score: float
    status: str


@dataclass
class Bubble:
    """The churn the UI shows. The model is steered by ``surfaced`` only."""

    rows: list[BubbleRow]
    surfaced: list[str]
    noise: int
    arousal: float
    notes: list[str]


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
    relation_ids: tuple[int, ...] = ()
    bubble: Bubble | None = None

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
class _Scored:
    cand: Candidate
    benefit: float
    risk: float
    accuracy: float
    affect: float
    score: float
    status: str = "candidate"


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
        relations: list[AliveRelation] | None = None,
        arousal: float = 0.0,
    ) -> Thought:
        cfg = self.config
        arousal = max(0.0, float(arousal))
        sea = self._sea(
            emotion_vector,
            memories,
            embeddings,
            spark_labels,
            relations or [],
            arousal,
        )
        self.steps += 1
        futures = self._futures(sea, arousal)
        if not futures:
            return Thought.quiet(self.dim)
        return self._surface(
            futures,
            context=np.asarray(context, dtype=np.float64),
            emotion_vector=np.asarray(emotion_vector, dtype=np.float64),
            mood_vector=np.asarray(mood_vector, dtype=np.float64),
            velocity=np.asarray(velocity, dtype=np.float64),
            conflict=float(conflict),
            dt=float(dt),
            arousal=arousal,
        )

    # ------------------------------------------------------------------
    # Substrate sample → futures
    # ------------------------------------------------------------------
    def _sea(
        self,
        emotion_vector: np.ndarray,
        memories: list[MemoryTrace],
        embeddings: np.ndarray | None,
        spark_labels: list[str] | None,
        relations: list[AliveRelation],
        arousal: float,
    ) -> list[Candidate]:
        cfg = self.config
        bias = unit(emotion_vector)
        out: list[Candidate] = []
        # Pressure raises the noise count. At rest this is just sea_noise.
        n_noise = int(cfg.sea_noise) + int(np.floor(cfg.noise_from_arousal * arousal))
        for _ in range(n_noise):
            vec = self.rng.normal(size=self.dim)
            vec = unit(vec)
            if float(np.linalg.norm(bias)) > 0:
                vec = unit(vec + cfg.noise_emotion_bias * bias)
            out.append(
                Candidate(vector=vec, source="noise", gloss="flicker", confidence=0.05)
            )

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
                out.append(
                    Candidate(
                        vector=unit(tr.key),
                        source="memory",
                        gloss=_clip(tr.text),
                        confidence=float(np.clip(tr.confidence, 0.0, 1.0)),
                        trace_id=tr.id,
                        memory_ids=(int(tr.id),),
                    )
                )

        if embeddings is not None and cfg.sea_sparks > 0 and len(embeddings) > 0:
            out.extend(self._sparks(embeddings, spark_labels or [], bias))

        if relations:
            sampled = {c.trace_id for c in out if c.trace_id is not None}
            ranked: list[tuple[float, AliveRelation]] = []
            for rel in relations:
                if rel.memory_ids and sampled and not (set(rel.memory_ids) & sampled):
                    continue
                align = 1.0
                if float(np.linalg.norm(bias)) > 0.0 and float(np.linalg.norm(rel.emotion_latent)) > 0.0:
                    align = float(
                        np.exp(cfg.emotion_sample_bias * float(np.dot(unit(rel.emotion_latent), bias)))
                    )
                ranked.append((max(rel.strength, 1e-6) * align, rel))
            ranked.sort(key=lambda item: -item[0])
            cap = max(cfg.sea_memory, 1) + 2
            for _, rel in ranked[:cap]:
                out.append(
                    Candidate(
                        vector=unit(rel.vector),
                        source="relation",
                        gloss=rel.label,
                        confidence=float(np.clip(rel.strength, 0.0, 1.0)),
                        relation_ids=(int(rel.id),),
                        memory_ids=tuple(int(i) for i in rel.memory_ids),
                    )
                )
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
            # A real token embedding, but not something that was lived through.
            # Below the accuracy floor, so a spark cannot exile the noise
            # before any memory exists, and cannot outrank a memory once one does.
            found.append(
                Candidate(
                    vector=unit(rows[row]),
                    source="spark",
                    gloss=label[:24],
                    confidence=0.25,
                )
            )
        return found

    def _futures(self, sea: list[Candidate], arousal: float) -> list[Candidate]:
        """Mix substrate pieces. Noise amplitude scales with arousal."""
        futures = list(sea)
        memories = [c for c in sea if c.source == "memory"]
        relations = [c for c in sea if c.source == "relation"]
        amp = float(self.config.future_noise) * max(0.0, float(arousal))
        for mem in memories:
            for rel in relations:
                if mem.trace_id is None or mem.trace_id not in rel.memory_ids:
                    continue
                mix = unit(0.70 * unit(mem.vector) + 0.30 * unit(rel.vector))
                if amp > 0.0:
                    mix = unit(mix + amp * self.rng.normal(size=self.dim))
                conf = float(np.clip(0.5 * (mem.confidence + rel.confidence), 0.0, 1.0))
                futures.append(
                    Candidate(
                        vector=mix,
                        source="memory+relation",
                        gloss=_clip(f"{mem.gloss} ~ {rel.gloss}"),
                        confidence=conf,
                        trace_id=mem.trace_id,
                        relation_ids=rel.relation_ids,
                        memory_ids=mem.memory_ids,
                    )
                )
        if amp > 0.0 and memories:
            host = memories[0]
            noisy = unit(unit(host.vector) + amp * self.rng.normal(size=self.dim))
            futures.append(
                Candidate(
                    vector=noisy,
                    source="memory+noise",
                    gloss=_clip(f"{host.gloss} ~ noise"),
                    confidence=float(np.clip(host.confidence * (1.0 - min(amp, 0.85)), 0.05, 1.0)),
                    trace_id=host.trace_id,
                    memory_ids=host.memory_ids,
                )
            )
        return futures

    # ------------------------------------------------------------------
    # Filters, then one or two thoughts
    # ------------------------------------------------------------------
    def _surface(
        self,
        futures: list[Candidate],
        *,
        context: np.ndarray,
        emotion_vector: np.ndarray,
        mood_vector: np.ndarray,
        velocity: np.ndarray,
        conflict: float,
        dt: float,
        arousal: float,
    ) -> Thought:
        cfg = self.config
        anchor = context
        if float(np.linalg.norm(anchor)) < 1e-6:
            anchor = emotion_vector
        anchor_u = unit(anchor)
        emo = unit(emotion_vector)
        mind = velocity if float(np.linalg.norm(velocity)) > 1e-6 else mood_vector
        mind_u = unit(mind)

        scored: list[_Scored] = []
        for cand in futures:
            vec = unit(cand.vector)
            # Benefit: HEURISTIC. Cosine with the current hidden state
            # (what the turn is about). Not a measured reward.
            benefit = float(np.dot(vec, anchor_u)) if float(np.linalg.norm(anchor_u)) > 0 else 0.0
            # Affect: measured cosine with the emotion latent.
            affect = float(np.dot(vec, emo)) if float(np.linalg.norm(emo)) > 0 else 0.0
            mind_cos = float(np.dot(vec, mind_u)) if float(np.linalg.norm(mind_u)) > 0 else 0.0
            # Risk: HEURISTIC. Opposition to the mood, or to the way the
            # emotion is moving. Ungrounded noise is marked riskier.
            # Not a forecast of harm.
            risk = float(np.clip(0.5 - 0.5 * mind_cos, 0.0, 1.0))
            if cand.confidence < 0.2:
                risk = min(1.0, risk + 0.15)
            accuracy = float(np.clip(cand.confidence, 0.0, 1.0))
            score = 0.50 * benefit + 0.30 * affect + 0.20 * mind_cos
            scored.append(
                _Scored(
                    cand=cand,
                    benefit=benefit,
                    risk=risk,
                    accuracy=accuracy,
                    affect=affect,
                    score=score,
                )
            )

        # Accuracy. Drop what is mostly noise when something grounded is present.
        grounded = [item for item in scored if item.accuracy >= cfg.accuracy_floor]
        if grounded:
            _mark_dropped(scored, grounded, "pruned-accuracy")
            pool = grounded
        else:
            pool = scored

        # Benefit. Keep the pieces that agree with the current state.
        pool.sort(key=lambda item: -item.benefit)
        keep_b = cfg.l1_keep
        if len(pool) > keep_b:
            _mark_dropped(scored, pool[:keep_b], "pruned-benefit")
            pool = pool[:keep_b]

        # Risk. Drop what pulls hard against the mood.
        safe = [item for item in pool if item.risk <= cfg.risk_ceiling]
        if safe:
            _mark_dropped(scored, safe, "pruned-risk")
            pool = safe
        elif pool:
            pool = sorted(pool, key=lambda item: item.risk)[: max(1, cfg.l2_keep)]
            _mark_dropped(scored, pool, "pruned-risk")

        # Affect re-ranks what survived. The weights are the old relational
        # mix: on-topic, then emotion, then whatever is changing.
        pool.sort(key=lambda item: -item.score)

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
        keep_a = cfg.l2_keep
        if self.charge >= 1.0 and len(pool) > keep_a:
            self.charge = 0.0
            surprise = True
            lower = pool[len(pool) // 2 :]
            pick = lower[int(self.rng.integers(0, len(lower)))]
            pick.score = pick.score + 1.0
            top = list(pool[: max(keep_a - 1, 0)])
            if all(item is not pick for item in top):
                top.append(pick)
            top.sort(key=lambda item: -item.score)
            _mark_dropped(scored, top, "pruned-affect")
            pool = top
        elif len(pool) > keep_a:
            _mark_dropped(scored, pool[:keep_a], "pruned-affect")
            pool = pool[:keep_a]

        for item in pool:
            if item.status == "candidate":
                item.status = "survivor"

        thought = self._emergent([(item.cand, item.score) for item in pool], surprise)
        used = 2 if thought.blended and len(pool) >= 2 else (1 if pool else 0)
        for index, item in enumerate(pool):
            if index < used:
                item.status = "surfaced"
        ids: list[int] = []
        for item in pool[:used]:
            for ident in item.cand.relation_ids:
                if ident not in ids:
                    ids.append(ident)
        thought.relation_ids = tuple(ids)
        notes = [
            f"memories {sum(1 for c in futures if c.source == 'memory')}",
            f"relations {sum(1 for c in futures if c.source == 'relation')}",
            f"futures {len(futures)}",
            f"noise {sum(1 for c in futures if c.source == 'noise')}",
            f"arousal {arousal:.2f}",
        ]
        thought.bubble = Bubble(
            rows=[
                BubbleRow(
                    gloss=item.cand.gloss,
                    source=item.cand.source,
                    benefit=item.benefit,
                    risk=item.risk,
                    accuracy=item.accuracy,
                    affect=item.affect,
                    score=item.score,
                    status=item.status,
                )
                for item in scored
            ],
            surfaced=[thought.gloss] if thought.source != "none" else [],
            noise=sum(1 for c in futures if "noise" in c.source),
            arousal=arousal,
            notes=notes,
        )
        return thought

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
            relation_ids=tuple(first.relation_ids),
        )


def _mark_dropped(all_items: list[_Scored], kept: list[_Scored], status: str) -> None:
    alive = {id(item) for item in kept}
    for item in all_items:
        if item.status == "candidate" and id(item) not in alive:
            item.status = status


def _clip(text: str, limit: int = 72) -> str:
    gloss = " ".join(text.replace("\n", " ").split())
    if len(gloss) > limit:
        return gloss[: limit - 3] + "..."
    return gloss


def _memory_weight(trace: MemoryTrace, bias: np.ndarray, config: VitalisConfig) -> float:
    """Weight by strength at ``t_ref``, then by alignment with the emotion latent.

    The engine passes ``samples_from_pool`` copies, which set ``strength0``
    and ``t_ref`` so this reads the decayed strength without touching the store.
    Emotional pressure is an exponential tilt on that weight: a trace whose
    key agrees with the current feeling is drawn more often.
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
