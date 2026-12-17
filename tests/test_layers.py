"""Substrate, futures, and the filters. No language model."""

import numpy as np
import pytest

from vitalis.config import VitalisConfig
from vitalis.engine import Vitalis
from vitalis.hosts.planted import mechanism_world
from vitalis.mathutil import unit
from vitalis.memory import MemoryTrace, initial_strength, stability_seconds
from vitalis.relations import RelationGraph, heuristic_mentions
from vitalis.subconscious import Candidate, Subconscious, samples_from_pool


def _trace(text: str, key: np.ndarray, ident: int, confidence: float = 1.0) -> MemoryTrace:
    key = unit(key)
    return MemoryTrace(
        id=ident,
        text=text,
        key=key,
        emotion=np.zeros(1),
        emotion_latent=key.copy(),
        arousal=0.0,
        valence=0.0,
        novelty=1.0,
        relevance=0.0,
        significance=1.0,
        strength0=1.0,
        tau=100.0,
        t_ref=0.0,
        confidence=confidence,
    )


def _sub(dim: int, **overrides) -> Subconscious:
    cfg = VitalisConfig(
        sea_noise=0,
        sea_memory=4,
        sea_sparks=0,
        surprise_rate=0.0,
        surprise_jitter=0.0,
        emotion_sample_bias=0.0,
        l1_keep=8,
        l2_keep=1,
        seed=0,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return Subconscious(dim=dim, config=cfg, rng=np.random.default_rng(0))


def _step(sub: Subconscious, context, memories, **kwargs):
    zeros = np.zeros(sub.dim)
    return sub.step(
        context=context,
        emotion_vector=kwargs.pop("emotion", zeros),
        mood_vector=kwargs.pop("mood", zeros),
        velocity=kwargs.pop("velocity", zeros),
        memories=memories,
        embeddings=None,
        spark_labels=None,
        conflict=0.0,
        dt=kwargs.pop("dt", 0.0),
        relations=kwargs.pop("relations", None),
        arousal=kwargs.pop("arousal", 0.0),
    )


def test_heuristic_mentions_are_labeled_as_such_and_find_friend():
    found = heuristic_mentions("My closest friend died this morning.")
    assert ("friend", "person") in found
    assert all(kind in {"person", "idea"} for _, kind in found)


def test_emotional_salience_keeps_a_link_after_a_flat_one_has_faded():
    cfg = VitalisConfig()
    graph = RelationGraph(4, cfg)
    flat = np.zeros(4)
    flat[0] = 1.0
    felt = np.zeros(4)
    felt[1] = 1.0
    graph.observe(
        text="flat",
        key=flat,
        emotion_latent=flat,
        now=0.0,
        salience=0.0,
        memory_id=1,
        mentions=[("flat", "idea")],
    )
    graph.observe(
        text="felt",
        key=felt,
        emotion_latent=felt,
        now=0.0,
        salience=3.0,
        memory_id=2,
        mentions=[("felt", "idea")],
    )
    felt_node = next(node for node in graph.nodes if node.label == "felt")
    flat_node = next(node for node in graph.nodes if node.label == "flat")
    assert felt_node.tau > flat_node.tau * 5
    assert felt_node.strength0 == pytest.approx(initial_strength(3.0, cfg))
    assert flat_node.tau == pytest.approx(stability_seconds(0.0, cfg))
    later = graph.alive(500.0)
    labels = {item.label for item in later}
    assert "felt" in labels
    assert "flat" not in labels


def test_relationship_mix_pulls_the_future_toward_the_linked_person():
    dim = 6
    context = np.zeros(dim)
    context[0] = 1.0
    park = np.zeros(dim)
    park[1] = 1.0
    clips = np.zeros(dim)
    clips[2] = 1.0
    sub = _sub(dim, sea_memory=2)
    memories = samples_from_pool(
        [_trace("the park", park, 1), _trace("paperclips", clips, 2)],
        0.0,
    )
    alone = _step(sub, context, memories)
    assert abs(float(np.dot(alone.vector, context))) < 0.15

    graph = RelationGraph(dim, VitalisConfig(relation_similar=0.99))
    graph.observe(
        text="the park",
        key=park,
        emotion_latent=park,
        now=0.0,
        salience=1.0,
        memory_id=1,
        mentions=[("friend", "person")],
    )
    # The stored event key is `park`. Point the person at the current context
    # so the mix, not either raw memory, is what lines up with the turn.
    friend = next(node for node in graph.nodes if node.label == "friend")
    friend.vector = unit(context)
    linked = _step(sub, context, memories, relations=graph.alive(0.0))
    assert "friend" in linked.gloss
    assert float(np.dot(linked.vector, context)) > 0.25
    assert linked.bubble is not None
    assert any(row.status.startswith("pruned") for row in linked.bubble.rows)


def test_accuracy_filter_drops_context_matched_noise():
    dim = 4
    context = np.array([1.0, 0.0, 0.0, 0.0])
    orthogonal = np.array([0.0, 1.0, 0.0, 0.0])
    sub = _sub(dim)
    thought = sub._surface(
        [
            Candidate(vector=context, source="noise", gloss="flicker", confidence=0.05),
            Candidate(vector=orthogonal, source="memory", gloss="the park", confidence=1.0, trace_id=1),
        ],
        context=context,
        emotion_vector=np.zeros(dim),
        mood_vector=np.zeros(dim),
        velocity=np.zeros(dim),
        conflict=0.0,
        dt=0.0,
        arousal=0.0,
    )
    assert thought.gloss.startswith("the park")
    assert any(row.status == "pruned-accuracy" and row.source == "noise" for row in thought.bubble.rows)


def test_risk_filter_drops_the_candidate_opposed_to_mood():
    dim = 4
    mood = np.array([1.0, 0.0, 0.0, 0.0])
    sub = _sub(dim, risk_ceiling=0.72)
    thought = sub._surface(
        [
            Candidate(vector=mood, source="memory", gloss="with the mood", confidence=1.0, trace_id=1),
            Candidate(vector=-mood, source="memory", gloss="against the mood", confidence=1.0, trace_id=2),
        ],
        context=np.zeros(dim),
        emotion_vector=np.zeros(dim),
        mood_vector=mood,
        velocity=np.zeros(dim),
        conflict=0.0,
        dt=0.0,
        arousal=0.0,
    )
    assert thought.gloss.startswith("with the mood")
    assert any(row.status == "pruned-risk" and "against" in row.gloss for row in thought.bubble.rows)


def test_affect_breaks_a_tie_toward_the_current_emotion():
    dim = 4
    context = np.array([0.0, 0.0, 1.0, 0.0])
    emotion = np.array([1.0, 0.0, 0.0, 0.0])
    aligned = unit(context + emotion)
    opposed = unit(context - emotion)
    sub = _sub(dim)
    thought = sub._surface(
        [
            Candidate(vector=opposed, source="memory", gloss="opposed", confidence=1.0, trace_id=1),
            Candidate(vector=aligned, source="memory", gloss="aligned", confidence=1.0, trace_id=2),
        ],
        context=context,
        emotion_vector=emotion,
        mood_vector=np.zeros(dim),
        velocity=np.zeros(dim),
        conflict=0.0,
        dt=0.0,
        arousal=0.0,
    )
    assert thought.gloss == "aligned"
    assert float(np.dot(unit(thought.vector), unit(emotion))) > 0.4


def test_arousal_adds_noise_futures():
    dim = 8
    context = np.zeros(dim)
    context[0] = 1.0
    quiet = _sub(dim, sea_noise=1, sea_memory=0, noise_from_arousal=4)
    loud = _sub(dim, sea_noise=1, sea_memory=0, noise_from_arousal=4)
    a = _step(quiet, context, [], arousal=0.0)
    b = _step(loud, context, [], arousal=2.0)
    assert a.bubble.noise == 1
    assert b.bubble.noise == 1 + 8


def test_emotion_biases_which_memory_is_drawn():
    dim = 4
    aligned_key = np.array([1.0, 0.0, 0.0, 0.0])
    other_key = np.array([0.0, 1.0, 0.0, 0.0])
    memories = samples_from_pool(
        [_trace("aligned", aligned_key, 1), _trace("other", other_key, 2)],
        0.0,
    )
    sub = _sub(
        dim,
        sea_memory=1,
        emotion_sample_bias=3.0,
        l2_keep=1,
    )
    hits = {"aligned": 0, "other": 0}
    for _ in range(40):
        thought = _step(sub, aligned_key, memories, emotion=aligned_key)
        if thought.gloss.startswith("aligned"):
            hits["aligned"] += 1
        elif thought.gloss.startswith("other"):
            hits["other"] += 1
    assert hits["aligned"] > hits["other"] * 2


def test_only_one_or_two_thoughts_are_marked_surfaced():
    dim = 4
    context = np.array([1.0, 0.0, 0.0, 0.0])
    cands = []
    for index in range(6):
        vec = np.zeros(dim)
        vec[index % dim] = 1.0
        cands.append(Candidate(vector=vec, source="memory", gloss=f"m{index}", confidence=1.0, trace_id=index))
    sub = _sub(dim, l1_keep=6, l2_keep=2, blend_margin=0.0)
    thought = sub._surface(
        cands,
        context=context,
        emotion_vector=np.zeros(dim),
        mood_vector=np.zeros(dim),
        velocity=np.zeros(dim),
        conflict=0.0,
        dt=0.0,
        arousal=0.0,
    )
    surfaced = [row for row in thought.bubble.rows if row.status == "surfaced"]
    assert 1 <= len(surfaced) <= 2
    assert len(thought.bubble.surfaced) <= 2


def test_engine_keeps_the_friend_link_into_the_next_turn(tmp_path):
    host = mechanism_world(seed=0)
    engine = Vitalis(
        host,
        host.basis,
        VitalisConfig(seed=0, auto_wall_clock=False, sea_noise=0, sea_sparks=0, imagine_blends=False),
    )
    engine.respond("My closest friend died this morning.")
    friend = next(node for node in engine.relations.nodes if node.label == "friend")
    assert friend.kind == "person"
    before = friend.strength_at(engine.field.t)
    engine.dwell(2.0)
    assert any(node.label == "friend" for node in engine.relations.nodes)
    path = tmp_path / "life.npz"
    engine.save_state(path)
    fresh = Vitalis(
        host,
        host.basis,
        VitalisConfig(seed=1, auto_wall_clock=False),
    )
    fresh.load_state(path)
    again = next(node for node in fresh.relations.nodes if node.label == "friend")
    assert again.kind == "person"
    assert again.strength_at(fresh.field.t) == pytest.approx(friend.strength_at(engine.field.t))
    assert before > 0.0
