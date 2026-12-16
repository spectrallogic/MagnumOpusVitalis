"""The four-layer subconscious, with a fixed seed and no model."""

import numpy as np
import pytest

from vitalis.config import VitalisConfig
from vitalis.mathutil import unit
from vitalis.memory import MemoryTrace
from vitalis.subconscious import Candidate, Subconscious, samples_from_pool


def _trace(text: str, key: np.ndarray, ident: int) -> MemoryTrace:
    key = unit(key)
    return MemoryTrace(
        id=ident,
        text=text,
        key=key,
        emotion=np.zeros(1),
        emotion_latent=key,
        arousal=0.0,
        valence=0.0,
        novelty=1.0,
        relevance=0.0,
        significance=1.0,
        strength0=1.0,
        tau=100.0,
        t_ref=0.0,
        confidence=1.0,
    )


def _step(sub: Subconscious, context: np.ndarray, memories, dt: float = 1.0):
    zeros = np.zeros(sub.dim)
    return sub.step(
        context=context,
        emotion_vector=zeros,
        mood_vector=zeros,
        velocity=zeros,
        memories=memories,
        embeddings=None,
        spark_labels=None,
        conflict=0.0,
        dt=dt,
    )


def test_associative_layer_keeps_the_resonant_memory():
    dim = 6
    context = np.zeros(dim)
    context[0] = 1.0
    aligned = _trace("the park", context, 1)
    other = np.zeros(dim)
    other[1] = 1.0
    orthogonal = _trace("paperclips", other, 2)
    cfg = VitalisConfig(
        sea_noise=0,
        sea_memory=2,
        sea_sparks=0,
        surprise_rate=0.0,
        l1_keep=2,
        l2_keep=1,
        emotion_sample_bias=0.0,
    )
    sub = Subconscious(dim=dim, config=cfg, rng=np.random.default_rng(0))
    thought = _step(sub, context, samples_from_pool([aligned, orthogonal], 0.0))
    assert thought.source == "memory"
    assert thought.gloss.startswith("the park")
    assert float(np.dot(thought.vector, context)) > 0.99


def test_surprise_charge_opens_and_must_rebuild():
    dim = 8
    cfg = VitalisConfig(
        sea_noise=6,
        sea_memory=0,
        sea_sparks=0,
        surprise_rate=5.0,
        surprise_jitter=0.0,
        l1_keep=6,
        l2_keep=2,
    )
    sub = Subconscious(dim=dim, config=cfg, rng=np.random.default_rng(1))
    context = unit(np.arange(dim, dtype=np.float64) + 1.0)
    first = _step(sub, context, [], dt=1.0)
    assert first.surprise
    assert sub.charge == 0.0
    second = _step(sub, context, [], dt=0.0)
    assert not second.surprise


def test_same_seed_same_thought():
    dim = 8
    cfg = VitalisConfig(sea_noise=4, sea_sparks=0, sea_memory=0, surprise_rate=0.0)

    def vector(seed: int) -> np.ndarray:
        sub = Subconscious(dim=dim, config=cfg, rng=np.random.default_rng(seed))
        context = np.zeros(dim)
        context[2] = 1.0
        return _step(sub, context, []).vector.copy()

    assert np.allclose(vector(7), vector(7))
    assert not np.allclose(vector(7), vector(8))


def test_blend_vector_lies_between_parents():
    sub = Subconscious(dim=4, config=VitalisConfig(blend_margin=0.5), rng=np.random.default_rng(0))
    first = Candidate(vector=np.array([1.0, 0.0, 0.0, 0.0]), source="memory", gloss="left", trace_id=1)
    second = Candidate(vector=np.array([0.0, 1.0, 0.0, 0.0]), source="memory", gloss="right", trace_id=2)
    thought = sub._emergent([(first, 1.0), (second, 0.9)], surprise=False)
    assert thought.blended
    assert thought.parent_sources == ("memory", "memory")
    assert thought.parent_ids == (1, 2)
    assert thought.vector[0] == pytest.approx(thought.vector[1])
    assert thought.vector[0] == pytest.approx(np.sqrt(0.5))
