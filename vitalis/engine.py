"""The overlay: pressure, memory, subconscious, and a steering vector.

``Vitalis`` does not load a model. It sits on a host that can encode text to
a hidden state and generate with an optional residual addend. Engine time
moves only when asked, so tests can advance an hour in one call and a chat
session can follow the wall clock between turns.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vitalis.appraise import appraise
from vitalis.basis import EmotionBasis
from vitalis.config import VitalisConfig
from vitalis.mathutil import cosine, unit
from vitalis.memory import MemoryStore, Recall
from vitalis.pressure import PressureField
from vitalis.relations import RelationGraph
from vitalis.subconscious import Bubble, Subconscious, Thought, samples_from_pool


@dataclass
class Turn:
    user: str
    reply: str
    unsteered: str | None
    appraisal: np.ndarray
    emotion: np.ndarray
    mood: np.ndarray
    blend: np.ndarray
    conflict: float
    intensity: float
    valence: float
    unnamed_pressure: float
    recalls: list[Recall]
    thought: Thought
    steering_norm: float
    encoded_id: int | None
    time_s: float
    bubble: Bubble | None = None


class Vitalis:
    def __init__(self, host, basis: EmotionBasis, config: VitalisConfig | None = None):
        self.host = host
        self.basis = basis
        self.config = config or VitalisConfig()
        host_dim = int(getattr(host, "hidden_size"))
        if host_dim != basis.hidden_size:
            raise ValueError(
                f"host hidden size {host_dim} != basis hidden size {basis.hidden_size}"
            )
        self.field = PressureField(basis, self.config)
        self.memory = MemoryStore(basis.hidden_size, self.config)
        self.relations = RelationGraph(basis.hidden_size, self.config)
        self.rng = np.random.default_rng(self.config.seed)
        self.subconscious = Subconscious(
            dim=basis.hidden_size, config=self.config, rng=self.rng
        )
        self.messages: list[dict] = []
        self.last_hidden: np.ndarray | None = None
        self._velocity = np.zeros(basis.hidden_size, dtype=np.float64)
        self._prev_emotion = np.zeros(basis.hidden_size, dtype=np.float64)
        self._last_wall: float | None = None
        self.sparks: np.ndarray | None = None
        self.spark_labels: list[str] | None = None
        self._load_sparks()

    def _load_sparks(self) -> None:
        table_fn = getattr(self.host, "spark_table", None)
        if table_fn is None:
            return
        try:
            table = table_fn(self.config.spark_count, seed=self.config.seed)
        except TypeError:
            table = table_fn(self.config.spark_count)
        if table is None:
            return
        vectors, labels = table
        vectors = np.asarray(vectors, dtype=np.float64)
        if vectors.ndim != 2 or vectors.shape[1] != self.basis.hidden_size:
            return
        self.sparks = vectors
        self.spark_labels = list(labels)

    # ------------------------------------------------------------------
    # Time
    # ------------------------------------------------------------------
    def elapse(self, seconds: float) -> None:
        seconds = float(seconds)
        self.field.elapse(seconds)
        self.memory.prune(self.field.t)
        current = self.field.emotion_latent()
        self._velocity = (current - self._prev_emotion) / max(seconds, 1e-6)
        self._prev_emotion = current.copy()

    def dwell(self, seconds: float) -> list[Thought]:
        """Advance engine time and let the subconscious run while idle."""
        thoughts: list[Thought] = []
        left = float(seconds)
        if left < 0:
            raise ValueError("seconds must be non-negative")
        while left > 1e-9:
            step = min(float(self.config.dwell_interval_s), left)
            self.elapse(step)
            context = self.last_hidden if self.last_hidden is not None else self.field.mood_latent()
            thoughts.append(self._dream(context, dt=step))
            left -= step
        return thoughts

    # ------------------------------------------------------------------
    # A turn
    # ------------------------------------------------------------------
    def respond(
        self,
        text: str,
        *,
        max_new_tokens: int | None = None,
        compare: bool = False,
    ) -> Turn:
        text = text.strip()
        if not text:
            raise ValueError("text is empty")
        self._sync_wall_clock()
        hidden = np.asarray(self.host.encode(text), dtype=np.float64)
        # Memory lives in the baseline-centered space. Raw hidden states of a
        # small model are close to each other (cosine ~0.8 for unrelated
        # sentences); the neutral baseline removes that shared component.
        centered = hidden - self.basis.baseline
        force, felt = appraise(hidden, self.basis, self.config.appraisal_gain)
        self.field.impulse(force)
        self.elapse(self.config.settle_s)

        recalls = self.memory.recall(centered, self.field.a, self.field.t)
        for item in recalls:
            kick = (
                self.config.reevoke_gain
                * item.strength
                * max(0.0, item.cosine)
                * item.trace.confidence
                * item.trace.emotion_latent
            )
            self.field.impulse(kick)
            self.memory.rehearse(item.trace, self.field.t)
        if recalls:
            self.elapse(self.config.reevoke_settle_s)

        thought = self._dream(centered, dt=self.config.settle_s)
        delta = self.steering_delta(thought, recalls)
        messages = self.messages + [{"role": "user", "content": text}]
        ntok = self.config.max_new_tokens if max_new_tokens is None else int(max_new_tokens)
        unsteered = None
        if compare:
            unsteered = self.host.generate(messages, None, ntok)
        reply = self.host.generate(messages, delta, ntok)

        reply_centered = centered
        if reply.strip():
            reply_centered = np.asarray(self.host.encode(reply), dtype=np.float64) - self.basis.baseline
        key = unit(0.70 * centered + 0.30 * reply_centered)
        if float(np.linalg.norm(key)) < 1e-8:
            key = unit(centered)
        relevance = 0.0 if self.last_hidden is None else max(0.0, cosine(key, self.last_hidden))
        encoded = None
        if float(np.linalg.norm(key)) > 0:
            encoded = self.memory.encode(
                text=f"User: {text}\nSelf: {reply}",
                key=key,
                emotion=self.field.a.copy(),
                emotion_latent=self.field.emotion_latent(),
                valence=self.field.valence(),
                now=self.field.t,
                relevance=relevance,
            )
            self.relations.observe(
                text=text,
                key=key,
                emotion_latent=self.field.emotion_latent(),
                now=self.field.t,
                salience=float(encoded.significance) if encoded is not None else float(self.field.intensity()),
                memory_id=None if encoded is None else int(encoded.id),
            )
        self.last_hidden = centered.copy()
        self.messages = messages + [{"role": "assistant", "content": reply}]
        cap = max(2, int(self.config.max_history_turns) * 2)
        if len(self.messages) > cap:
            self.messages = self.messages[-cap:]
        return Turn(
            user=text,
            reply=reply,
            unsteered=unsteered,
            appraisal=felt,
            emotion=self.field.a.copy(),
            mood=self.field.m.copy(),
            blend=self.field.blend_coords(),
            conflict=self.field.conflict(),
            intensity=self.field.intensity(),
            valence=self.field.valence(),
            unnamed_pressure=self.field.unnamed(),
            recalls=recalls,
            thought=thought,
            steering_norm=float(np.linalg.norm(delta)),
            encoded_id=None if encoded is None else encoded.id,
            time_s=self.field.t,
            bubble=thought.bubble,
        )

    def steering_delta(self, thought: Thought, recalls: list[Recall]) -> np.ndarray:
        """Activation-addition vector in hidden space. Zero when nothing is felt."""
        delta = np.zeros(self.basis.hidden_size, dtype=np.float64)
        blend = self.field.blend_latent()
        blend_norm = float(np.linalg.norm(blend))
        if blend_norm > 1e-8:
            intensity = float(np.tanh(blend_norm))
            delta += self.config.emotion_alpha * intensity * (blend / blend_norm)
        thought_norm = float(np.linalg.norm(thought.vector))
        if thought.salience > 0.0 and thought_norm > 1e-8:
            delta += self.config.subconscious_alpha * thought.salience * (thought.vector / thought_norm)
        memory_vec = np.zeros(self.basis.hidden_size, dtype=np.float64)
        mass = 0.0
        for item in recalls:
            if item.cosine <= 0.0:
                continue
            weight = item.cosine * item.strength * item.trace.confidence
            memory_vec += weight * unit(item.trace.key)
            mass += weight
        memory_norm = float(np.linalg.norm(memory_vec))
        if memory_norm > 1e-8 and mass > 0.0:
            delta += self.config.memory_alpha * float(np.tanh(mass)) * (memory_vec / memory_norm)
        return delta

    def snapshot(self) -> dict:
        return {
            "t": self.field.t,
            "emotion": {n: float(v) for n, v in zip(self.basis.names, self.field.a)},
            "mood": {n: float(v) for n, v in zip(self.basis.names, self.field.m)},
            "conflict": self.field.conflict(),
            "intensity": self.field.intensity(),
            "valence": self.field.valence(),
            "unnamed_pressure": self.field.unnamed(),
            "pressure_norm": float(np.linalg.norm(self.field.P)),
            "memories": [
                {
                    "id": tr.id,
                    "text": tr.text,
                    "source": tr.source,
                    "strength": tr.strength_at(self.field.t),
                    "significance": tr.significance,
                    "faded": tr.faded,
                    "rehearsals": tr.rehearsals,
                }
                for tr in self.memory.traces
            ],
            "forgotten": [item.text for item in self.memory.forgotten],
            "surprise_charge": self.subconscious.charge,
            "relations": [
                {
                    "id": node.id,
                    "kind": node.kind,
                    "label": node.label,
                    "strength": node.strength_at(self.field.t),
                    "salience": node.salience,
                }
                for node in self.relations.nodes
            ],
        }

    # ------------------------------------------------------------------
    # Persistence of *state*. The basis is a separate file: it belongs to
    # the host model, not to one life.
    # ------------------------------------------------------------------
    def save_state(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        traces = []
        arrays: dict[str, np.ndarray] = {
            "P": self.field.P,
            "a": self.field.a,
            "m": self.field.m,
            "velocity": self._velocity,
            "prev_emotion": self._prev_emotion,
            "last_hidden": (
                self.last_hidden
                if self.last_hidden is not None
                else np.zeros(0, dtype=np.float64)
            ),
        }
        for trace in self.memory.traces:
            traces.append(
                {
                    "id": trace.id,
                    "text": trace.text,
                    "arousal": trace.arousal,
                    "valence": trace.valence,
                    "novelty": trace.novelty,
                    "relevance": trace.relevance,
                    "significance": trace.significance,
                    "strength0": trace.strength0,
                    "tau": trace.tau,
                    "t_ref": trace.t_ref,
                    "rehearsals": trace.rehearsals,
                    "source": trace.source,
                    "confidence": trace.confidence,
                    "faded": trace.faded,
                }
            )
            arrays[f"key_{trace.id}"] = trace.key
            arrays[f"emo_{trace.id}"] = trace.emotion
            arrays[f"lat_{trace.id}"] = trace.emotion_latent
        meta = {
            "version": 2,
            "t": self.field.t,
            "charge": self.subconscious.charge,
            "messages": self.messages,
            "next_id": self.memory._next_id,
            "model_id": self.basis.model_id,
            "traces": traces,
        }
        rel_meta, rel_arrays = self.relations.export()
        meta["relations"] = rel_meta
        arrays.update(rel_arrays)
        np.savez_compressed(path, meta=np.asarray(json.dumps(meta)), **arrays)

    def load_state(self, path: str | Path) -> None:
        from vitalis.memory import MemoryTrace

        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            version = int(meta.get("version", 0))
            if version not in (1, 2):
                raise ValueError("unrecognized state file")
            if meta.get("model_id") != self.basis.model_id:
                raise ValueError(
                    f"state belongs to {meta.get('model_id')}, this basis is {self.basis.model_id}"
                )
            self.field.P = np.asarray(data["P"], dtype=np.float64).copy()
            self.field.a = np.asarray(data["a"], dtype=np.float64).copy()
            self.field.m = np.asarray(data["m"], dtype=np.float64).copy()
            self.field.t = float(meta["t"])
            self._velocity = np.asarray(data["velocity"], dtype=np.float64).copy()
            self._prev_emotion = np.asarray(data["prev_emotion"], dtype=np.float64).copy()
            last = np.asarray(data["last_hidden"], dtype=np.float64)
            self.last_hidden = None if last.size == 0 else last.copy()
            self.subconscious.charge = float(meta["charge"])
            self.messages = list(meta["messages"])
            self.memory.traces = []
            self.memory.forgotten = []
            self.memory._next_id = int(meta["next_id"])
            for item in meta["traces"]:
                ident = int(item["id"])
                self.memory.traces.append(
                    MemoryTrace(
                        id=ident,
                        text=item["text"],
                        key=np.asarray(data[f"key_{ident}"], dtype=np.float64).copy(),
                        emotion=np.asarray(data[f"emo_{ident}"], dtype=np.float64).copy(),
                        emotion_latent=np.asarray(data[f"lat_{ident}"], dtype=np.float64).copy(),
                        arousal=float(item["arousal"]),
                        valence=float(item["valence"]),
                        novelty=float(item["novelty"]),
                        relevance=float(item["relevance"]),
                        significance=float(item["significance"]),
                        strength0=float(item["strength0"]),
                        tau=float(item["tau"]),
                        t_ref=float(item["t_ref"]),
                        rehearsals=int(item["rehearsals"]),
                        source=item["source"],
                        confidence=float(item["confidence"]),
                        faded=bool(item["faded"]),
                    )
                )
            if version >= 2 and isinstance(meta.get("relations"), dict):
                self.relations.restore(meta["relations"], data)

    # ------------------------------------------------------------------
    def _dream(self, context: np.ndarray, dt: float) -> Thought:
        pool = samples_from_pool(self.memory.pool(self.field.t), self.field.t)
        thought = self.subconscious.step(
            context=np.asarray(context, dtype=np.float64),
            emotion_vector=self.field.emotion_latent(),
            mood_vector=self.field.mood_latent(),
            velocity=self._velocity,
            memories=pool,
            embeddings=self.sparks,
            spark_labels=self.spark_labels,
            conflict=self.field.conflict(),
            dt=float(dt),
            relations=self.relations.alive(self.field.t),
            arousal=float(np.linalg.norm(self.field.a)),
        )
        if thought.relation_ids:
            self.relations.rehearse(thought.relation_ids, self.field.t)
        if thought.salience > 0.0 and float(np.linalg.norm(thought.vector)) > 1e-8:
            self.field.impulse(self.config.thought_force * thought.salience * unit(thought.vector))
        self._maybe_imagine(thought)
        return thought

    def _maybe_imagine(self, thought: Thought) -> None:
        if not self.config.imagine_blends or not thought.blended:
            return
        if thought.parent_sources != ("memory", "memory"):
            return
        if not thought.parent_ids or not thought.parent_vectors or not thought.parent_glosses:
            return
        parents = []
        for ident in thought.parent_ids:
            found = next((tr for tr in self.memory.traces if tr.id == ident), None)
            if found is None:
                return
            parents.append(found)
        key = unit(thought.parent_vectors[0] + thought.parent_vectors[1])
        if float(np.linalg.norm(key)) < 1e-8:
            return
        self.memory.encode_imagined(
            text=f"imagined: {thought.parent_glosses[0]} ~ {thought.parent_glosses[1]}",
            key=key,
            emotion=0.5 * (parents[0].emotion + parents[1].emotion),
            emotion_latent=0.5 * (parents[0].emotion_latent + parents[1].emotion_latent),
            valence=0.5 * (parents[0].valence + parents[1].valence),
            now=self.field.t,
        )

    def _sync_wall_clock(self) -> None:
        now = time.monotonic()
        if self.config.auto_wall_clock and self._last_wall is not None:
            gap = now - self._last_wall
            if gap > 0:
                self.elapse(gap)
        self._last_wall = now
