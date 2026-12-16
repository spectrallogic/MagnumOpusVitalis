"""Salience, Ebbinghaus forgetting, recall, rehearsal. No models."""

import copy

import numpy as np

from vitalis.config import VitalisConfig
from vitalis.mathutil import unit
from vitalis.memory import (
    MemoryStore,
    initial_strength,
    retained_strength,
    significance,
    stability_seconds,
)


def _cfg(**overrides) -> VitalisConfig:
    cfg = VitalisConfig()
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return cfg


def test_significance_formula_and_emotional_stability():
    cfg = _cfg()
    low = significance(0.05, 0.2, 0.0, 0.0, 0, cfg)
    high = significance(1.4, 0.2, -0.8, 0.1, 0, cfg)
    assert high > low
    assert stability_seconds(high, cfg) > 3.0 * stability_seconds(low, cfg)
    assert initial_strength(high, cfg) > initial_strength(low, cfg)
    age = 600.0
    low_left = retained_strength(initial_strength(low, cfg), stability_seconds(low, cfg), age)
    high_left = retained_strength(initial_strength(high, cfg), stability_seconds(high, cfg), age)
    assert low_left < cfg.forget_threshold
    assert high_left > cfg.fade_threshold
    # The curve is exactly exponential in the age.
    tau = stability_seconds(high, cfg)
    w0 = initial_strength(high, cfg)
    assert retained_strength(w0, tau, 12.0) == w0 * np.exp(-12.0 / tau)


def test_store_forgets_the_faint_trace_and_keeps_the_emotional_one():
    cfg = _cfg(tau_min_s=8.0, tau_growth=1.4, tau_max_s=5000.0, forget_threshold=0.08, fade_threshold=0.25)
    store = MemoryStore(4, cfg)
    faint_key = unit(np.array([1.0, 0.0, 0.0, 0.0]))
    strong_key = unit(np.array([0.0, 1.0, 0.0, 0.0]))
    store.encode(
        text="paperclips",
        key=faint_key,
        emotion=np.array([0.02]),
        emotion_latent=np.zeros(4),
        valence=0.0,
        now=0.0,
    )
    store.encode(
        text="the loss",
        key=strong_key,
        emotion=np.array([1.3, 0.4]),
        emotion_latent=strong_key,
        valence=-0.8,
        now=0.0,
    )
    dropped = store.prune(400.0)
    texts = [item.text for item in dropped]
    assert "paperclips" in texts
    assert [trace.text for trace in store.traces] == ["the loss"]
    assert store.recall(strong_key, np.array([1.0, 0.0]), 400.0)[0].trace.text == "the loss"
    assert store.recall(faint_key, np.zeros(1), 400.0) == []


def test_mood_congruent_recall_breaks_a_tie():
    cfg = _cfg(consolidate_cosine=1.1, min_recall_cosine=0.0, mood_congruent=1.0)
    store = MemoryStore(4, cfg)
    key = unit(np.ones(4))
    store.encode(
        text="happy day",
        key=key,
        emotion=np.array([1.0, 0.0]),
        emotion_latent=np.zeros(4),
        valence=0.9,
        now=0.0,
    )
    store.encode(
        text="sad day",
        key=key,
        emotion=np.array([0.0, 1.0]),
        emotion_latent=np.zeros(4),
        valence=-0.9,
        now=0.0,
    )
    recalls = store.recall(key, np.array([0.0, 1.0]), 0.0, k=2)
    assert [item.trace.text for item in recalls] == ["sad day", "happy day"]


def test_rehearsal_restarts_the_curve_above_an_unrehearsed_twin():
    cfg = _cfg(tau_min_s=20.0, tau_growth=0.0, rehearsal_boost=0.5, consolidate_cosine=1.1)
    store = MemoryStore(4, cfg)
    key = unit(np.array([0.0, 0.0, 1.0, 0.0]))
    original = store.encode(
        text="a name",
        key=key,
        emotion=np.array([0.4]),
        emotion_latent=key,
        valence=0.2,
        now=0.0,
    )
    twin = copy.deepcopy(original)
    twin.id = 99
    store.traces.append(twin)
    store.rehearse(original, 30.0)
    assert original.strength_at(80.0) > twin.strength_at(80.0) * 1.2
    assert original.rehearsals == 1
    assert original.tau >= twin.tau


def test_imagined_traces_are_capped_and_labeled():
    cfg = _cfg(max_imagined_fraction=0.34)
    store = MemoryStore(4, cfg)
    lived = unit(np.array([1.0, 0.0, 0.0, 0.0]))
    store.encode(
        text="lived",
        key=lived,
        emotion=np.zeros(1),
        emotion_latent=lived,
        valence=0.0,
        now=0.0,
    )
    first = store.encode_imagined(
        text="blend",
        key=unit(np.array([0.0, 1.0, 0.0, 0.0])),
        emotion=np.zeros(1),
        emotion_latent=np.zeros(4),
        valence=0.0,
        now=0.0,
    )
    second = store.encode_imagined(
        text="another blend",
        key=unit(np.array([0.0, 0.0, 1.0, 0.0])),
        emotion=np.zeros(1),
        emotion_latent=np.zeros(4),
        valence=0.0,
        now=0.0,
    )
    assert first is not None and first.source == "imagined" and first.confidence < 1.0
    assert second is None


def test_near_duplicate_is_rehearsed_instead_of_stored_twice():
    store = MemoryStore(4, VitalisConfig(consolidate_cosine=0.9))
    key = unit(np.array([1.0, 0.2, 0.0, 0.0]))
    store.encode(
        text="short",
        key=key,
        emotion=np.array([0.5]),
        emotion_latent=key,
        valence=0.0,
        now=0.0,
    )
    again = store.encode(
        text="a longer wording of the same moment",
        key=key,
        emotion=np.array([0.5]),
        emotion_latent=key,
        valence=0.0,
        now=5.0,
    )
    assert len(store.traces) == 1
    assert again.rehearsals == 1
    assert "longer" in again.text
