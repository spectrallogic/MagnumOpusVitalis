"""Relationship substrate: links between people, events, and ideas.

This is the part of the bottom layer that is not a memory trace and not
noise. A node is a person, an event, or an idea. A link ties two nodes.
Both carry the emotion latent from the moment they were written, and both
decay with the same exponential the memory store uses, so a strongly felt
link outlasts a flat one.

Two signals are measured and one is not:

- The event vector is the memory key (a hidden state, or on the phone a
  MiniLM embedding). Similarity links are cosine between those vectors.
- Strength and the time constant come from the salience of the encoding,
  which already includes emotional magnitude.
- The labels (who is a person, which word is an idea) are a heuristic.
  ``heuristic_mentions`` is a lexicon plus a couple of shape rules. It is
  not the host model's judgment, and nothing here pretends it is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from vitalis.config import VitalisConfig
from vitalis.mathutil import cosine, unit
from vitalis.memory import initial_strength, retained_strength, stability_seconds


# Closed list. A hit is a person even in lowercase. This is a heuristic.
_PERSONS = frozenset(
    """
    friend mother father sister brother mom dad parent parents child children
    son daughter wife husband partner colleague neighbor neighbour doctor
    teacher boss cousin uncle aunt grandma grandfather grandmother grandpa
    """.split()
)

_STOP = frozenset(
    """
    a an the i me my we our you your he she it they them this that these those
    is am are was were be been being have has had do did does of to and or
    but if in on at for with from by as not no yes just so very really
    hello hi hey there what when where who how why
    closest always never something anything nothing everything
    """.split()
)

_WORD = re.compile(r"[A-Za-z][A-Za-z']+")


def heuristic_mentions(text: str) -> list[tuple[str, str]]:
    """Pull person and idea labels out of a turn.

    Heuristic, not a model. Persons are the closed lexicon above, or a
    capitalized word that is not the first word of a sentence. Ideas are
    leftover content words of length at least 5, at most four of them.
    The caller stores the turn itself as the event.
    """
    tokens = _WORD.findall(text)
    starts: set[str] = set()
    for sentence in re.split(r"[.!?]+", text):
        match = _WORD.match(sentence.strip())
        if match:
            starts.add(match.group(0))
    found: list[tuple[str, str]] = []
    seen: set[str] = set()
    for token in tokens:
        low = token.lower().replace("'", "")
        if not low or low in _STOP or low in seen:
            continue
        if low in _PERSONS:
            found.append((low, "person"))
            seen.add(low)
            continue
        if token[0].isupper() and token not in starts and len(token) >= 2:
            found.append((low, "person"))
            seen.add(low)
    ideas = 0
    for token in tokens:
        low = token.lower().replace("'", "")
        if not low or low in _STOP or low in seen or low in _PERSONS:
            continue
        if len(low) < 5:
            continue
        found.append((low, "idea"))
        seen.add(low)
        ideas += 1
        if ideas >= 4:
            break
    return found


@dataclass
class RelationNode:
    id: int
    kind: str  # "person" | "idea" | "event"
    label: str
    vector: np.ndarray
    emotion_latent: np.ndarray
    salience: float
    strength0: float
    tau: float
    t_ref: float
    memory_id: int | None = None

    def strength_at(self, now: float) -> float:
        return retained_strength(self.strength0, self.tau, now - self.t_ref)


@dataclass
class RelationLink:
    src: int
    dst: int
    kind: str  # "about" | "similar"
    weight: float
    tau: float
    t_ref: float

    def strength_at(self, now: float) -> float:
        return retained_strength(self.weight, self.tau, now - self.t_ref)


@dataclass
class AliveRelation:
    """A person or idea the futures layer is allowed to pick up."""

    id: int
    kind: str
    label: str
    vector: np.ndarray
    emotion_latent: np.ndarray
    strength: float
    memory_ids: tuple[int, ...]


@dataclass
class RelationGraph:
    dim: int
    config: VitalisConfig = field(default_factory=VitalisConfig)
    nodes: list[RelationNode] = field(default_factory=list)
    links: list[RelationLink] = field(default_factory=list)
    _next_id: int = 1

    def observe(
        self,
        *,
        text: str,
        key: np.ndarray,
        emotion_latent: np.ndarray,
        now: float,
        salience: float,
        memory_id: int | None,
        mentions: list[tuple[str, str]] | None = None,
    ) -> RelationNode | None:
        """Record an event and tie it to the people and ideas named in it.

        ``mentions`` overrides the heuristic extractor. Tests pass labels
        directly. Similarity links are cosine on the event keys, which is
        measured, not labeled by the heuristic.
        """
        key = unit(np.asarray(key, dtype=np.float64))
        if float(np.linalg.norm(key)) < 1e-8:
            return None
        latent = np.asarray(emotion_latent, dtype=np.float64).reshape(-1).copy()
        if latent.shape != (self.dim,):
            latent = np.zeros(self.dim, dtype=np.float64)
        now = float(now)
        salience = max(0.0, float(salience))
        event = self._upsert_event(memory_id, _short(text), key, latent, now, salience)
        pairs = heuristic_mentions(text) if mentions is None else list(mentions)
        for label, kind in pairs:
            node = self._upsert_named(label, kind, key, latent, now, salience)
            self._upsert_link(event.id, node.id, "about", now, salience)
        self._link_similar(event, now, salience)
        return event

    def alive(self, now: float) -> list[AliveRelation]:
        """Person and idea nodes still above the forgetting floor."""
        now = float(now)
        floor = self.config.forget_threshold
        by_id = {node.id: node for node in self.nodes}
        out: list[AliveRelation] = []
        for node in self.nodes:
            if node.kind == "event":
                continue
            strength = node.strength_at(now)
            if strength < floor:
                continue
            memory_ids: list[int] = []
            for link in self.links:
                if link.kind != "about" or link.strength_at(now) < floor:
                    continue
                if node.id not in (link.src, link.dst):
                    continue
                other_id = link.dst if link.src == node.id else link.src
                other = by_id.get(other_id)
                if other is None or other.kind != "event" or other.memory_id is None:
                    continue
                memory_ids.append(int(other.memory_id))
            out.append(
                AliveRelation(
                    id=node.id,
                    kind=node.kind,
                    label=node.label,
                    vector=node.vector.copy(),
                    emotion_latent=node.emotion_latent.copy(),
                    strength=strength,
                    memory_ids=tuple(memory_ids),
                )
            )
        return out

    def rehearse(self, node_ids: tuple[int, ...] | list[int], now: float) -> None:
        """A surfaced thought that used these nodes feeds strength back."""
        now = float(now)
        wanted = {int(i) for i in node_ids}
        for node in self.nodes:
            if node.id not in wanted:
                continue
            remaining = node.strength_at(now)
            node.strength0 = remaining * (1.0 + self.config.rehearsal_boost)
            node.t_ref = now
            node.salience = node.salience + self.config.rehearsal_weight
            node.tau = stability_seconds(node.salience, self.config)

    def export(self) -> tuple[dict, dict[str, np.ndarray]]:
        meta_nodes = []
        arrays: dict[str, np.ndarray] = {}
        for node in self.nodes:
            meta_nodes.append(
                {
                    "id": node.id,
                    "kind": node.kind,
                    "label": node.label,
                    "salience": node.salience,
                    "strength0": node.strength0,
                    "tau": node.tau,
                    "t_ref": node.t_ref,
                    "memory_id": node.memory_id,
                }
            )
            arrays[f"rnode_{node.id}"] = node.vector
            arrays[f"remo_{node.id}"] = node.emotion_latent
        meta_links = [
            {
                "src": link.src,
                "dst": link.dst,
                "kind": link.kind,
                "weight": link.weight,
                "tau": link.tau,
                "t_ref": link.t_ref,
            }
            for link in self.links
        ]
        return {"next_id": self._next_id, "nodes": meta_nodes, "links": meta_links}, arrays

    def restore(self, meta: dict, arrays: dict) -> None:
        self.nodes = []
        self.links = []
        self._next_id = int(meta.get("next_id", 1))
        for item in meta.get("nodes", []):
            ident = int(item["id"])
            self.nodes.append(
                RelationNode(
                    id=ident,
                    kind=str(item["kind"]),
                    label=str(item["label"]),
                    vector=np.asarray(arrays[f"rnode_{ident}"], dtype=np.float64).copy(),
                    emotion_latent=np.asarray(arrays[f"remo_{ident}"], dtype=np.float64).copy(),
                    salience=float(item["salience"]),
                    strength0=float(item["strength0"]),
                    tau=float(item["tau"]),
                    t_ref=float(item["t_ref"]),
                    memory_id=None if item.get("memory_id") is None else int(item["memory_id"]),
                )
            )
        for item in meta.get("links", []):
            self.links.append(
                RelationLink(
                    src=int(item["src"]),
                    dst=int(item["dst"]),
                    kind=str(item["kind"]),
                    weight=float(item["weight"]),
                    tau=float(item["tau"]),
                    t_ref=float(item["t_ref"]),
                )
            )

    # ------------------------------------------------------------------
    def _add(
        self,
        *,
        kind: str,
        label: str,
        vector: np.ndarray,
        emotion_latent: np.ndarray,
        now: float,
        salience: float,
        memory_id: int | None,
    ) -> RelationNode:
        node = RelationNode(
            id=self._next_id,
            kind=kind,
            label=label,
            vector=unit(vector),
            emotion_latent=np.asarray(emotion_latent, dtype=np.float64).copy(),
            salience=salience,
            strength0=initial_strength(salience, self.config),
            tau=stability_seconds(salience, self.config),
            t_ref=now,
            memory_id=memory_id,
        )
        self._next_id += 1
        self.nodes.append(node)
        return node

    def _touch(self, node: RelationNode, vector: np.ndarray, emotion_latent: np.ndarray, now: float, salience: float) -> None:
        mixed = unit(0.7 * node.vector + 0.3 * unit(vector))
        if float(np.linalg.norm(mixed)) > 0:
            node.vector = mixed
        if emotion_latent.shape == node.emotion_latent.shape:
            node.emotion_latent = 0.7 * node.emotion_latent + 0.3 * emotion_latent
        remaining = node.strength_at(now)
        node.salience = max(node.salience, salience)
        node.tau = stability_seconds(node.salience, self.config)
        node.strength0 = max(remaining, initial_strength(node.salience, self.config))
        node.t_ref = now

    def _upsert_event(self, memory_id, label, key, latent, now, salience) -> RelationNode:
        if memory_id is not None:
            for node in self.nodes:
                if node.kind == "event" and node.memory_id == memory_id:
                    self._touch(node, key, latent, now, salience)
                    node.label = label
                    return node
        return self._add(
            kind="event",
            label=label,
            vector=key,
            emotion_latent=latent,
            now=now,
            salience=salience,
            memory_id=memory_id,
        )

    def _upsert_named(self, label, kind, key, latent, now, salience) -> RelationNode:
        for node in self.nodes:
            if node.kind == kind and node.label == label:
                self._touch(node, key, latent, now, salience)
                return node
        return self._add(
            kind=kind,
            label=label,
            vector=key,
            emotion_latent=latent,
            now=now,
            salience=salience,
            memory_id=None,
        )

    def _upsert_link(self, src: int, dst: int, kind: str, now: float, salience: float) -> None:
        if src == dst:
            return
        a, b = (src, dst) if src < dst else (dst, src)
        for link in self.links:
            ends = (link.src, link.dst) if link.src < link.dst else (link.dst, link.src)
            if link.kind == kind and ends == (a, b):
                remaining = link.strength_at(now)
                link.weight = max(remaining, initial_strength(salience, self.config))
                link.tau = stability_seconds(max(salience, 0.0), self.config)
                link.t_ref = now
                return
        self.links.append(
            RelationLink(
                src=a,
                dst=b,
                kind=kind,
                weight=initial_strength(salience, self.config),
                tau=stability_seconds(salience, self.config),
                t_ref=now,
            )
        )

    def _link_similar(self, event: RelationNode, now: float, salience: float) -> None:
        threshold = float(self.config.relation_similar)
        for other in self.nodes:
            if other.kind != "event" or other.id == event.id:
                continue
            if cosine(event.vector, other.vector) >= threshold:
                self._upsert_link(event.id, other.id, "similar", now, salience)


def _short(text: str, limit: int = 72) -> str:
    gloss = " ".join(text.split())
    if len(gloss) > limit:
        return gloss[: limit - 3] + "..."
    return gloss
