"""Engine behavior on the planted host: steering, recall, persistence."""

import numpy as np
import pytest

from vitalis.appraise import appraise
from vitalis.basis import EmotionBasis
from vitalis.config import VitalisConfig
from vitalis.engine import Vitalis
from vitalis.hosts.planted import mechanism_world
from vitalis.subconscious import Thought


def _engine(**overrides) -> Vitalis:
    host = mechanism_world(seed=0)
    cfg = VitalisConfig(
        seed=0,
        auto_wall_clock=False,
        subconscious_alpha=0.0,
        memory_alpha=0.0,
        thought_force=0.0,
        sea_noise=0,
        sea_sparks=0,
        sea_memory=0,
        imagine_blends=False,
    )
    for key, value in overrides.items():
        setattr(cfg, key, value)
    return Vitalis(host, host.basis, cfg)


def test_appraise_uses_the_emotion_axis_and_ignores_its_orthogonal():
    basis = EmotionBasis.orthonormal(names=("joy", "sadness"), hidden_size=4, seed=0)
    hidden = basis.baseline + 2.0 * basis.projection_scale[1] * basis.directions[1]
    # Add a component in the leftover dimensions. It must not move the coordinates.
    leftover = np.linalg.lstsq(basis.directions.T, np.ones(4), rcond=None)
    orthogonal = np.ones(4) - basis.directions.T @ leftover[0]
    hidden = hidden + 5.0 * orthogonal
    force, coords = appraise(hidden, basis, gain=1.5)
    assert coords[0] == pytest.approx(0.0, abs=1e-8)
    assert coords[1] == pytest.approx(2.0, abs=1e-8)
    assert np.allclose(force, 1.5 * 2.0 * basis.directions[1], atol=1e-8)


def test_death_sentence_steers_along_the_sadness_and_fear_axes():
    engine = _engine()
    turn = engine.respond("My closest friend died this morning.")
    names = engine.basis.names
    assert turn.emotion[names.index("sadness")] > 0.35
    assert turn.emotion[names.index("fear")] > 0.5
    assert turn.emotion[names.index("joy")] < 0.05
    blend = turn.blend @ engine.basis.directions
    sadness = engine.basis.directions[names.index("sadness")]
    assert float(np.dot(blend, sadness)) > 0.2
    delta = engine.steering_delta(turn.thought, [])
    assert float(np.linalg.norm(delta)) > 0.5
    assert float(np.dot(delta, sadness)) > 0.0


def test_neutral_bench_recalls_the_death_and_sadness_returns():
    engine = _engine()
    engine.respond("My closest friend died this morning.")
    engine.dwell(12 * 60)
    sad = engine.basis.index("sadness")
    before = float(engine.field.a[sad])
    turn = engine.respond("I walked past the park bench we always sat on.")
    assert abs(turn.appraisal[sad]) < 0.2
    assert turn.emotion[sad] > before + 0.08
    assert any("died" in item.trace.text for item in turn.recalls)


def test_state_roundtrip(tmp_path):
    engine = _engine()
    engine.respond("Hello.")
    engine.respond("My closest friend died this morning.")
    path = tmp_path / "life.npz"
    engine.save_state(path)
    fresh = _engine()
    fresh.load_state(path)
    assert np.allclose(fresh.field.a, engine.field.a)
    assert np.allclose(fresh.field.m, engine.field.m)
    assert np.allclose(fresh.field.P, engine.field.P)
    assert [trace.text for trace in fresh.memory.traces] == [trace.text for trace in engine.memory.traces]
    assert fresh.messages == engine.messages


def test_imagined_blend_is_stored_as_imagined():
    engine = _engine(imagine_blends=True)
    engine.respond("Hello.")
    engine.respond("My closest friend died this morning.")
    first, second = engine.memory.traces[:2]
    thought = Thought(
        vector=np.zeros(engine.basis.hidden_size),
        source="memory+memory",
        gloss="blend",
        salience=0.5,
        surprise=False,
        blended=True,
        score=0.5,
        parent_sources=("memory", "memory"),
        parent_glosses=(first.text, second.text),
        parent_vectors=(first.key, second.key),
        parent_ids=(first.id, second.id),
    )
    engine._maybe_imagine(thought)
    imagined = [trace for trace in engine.memory.traces if trace.source == "imagined"]
    assert len(imagined) == 1
    assert imagined[0].confidence < 1.0
    assert imagined[0].text.startswith("imagined:")


def test_basis_cache_roundtrip(tmp_path):
    basis = EmotionBasis.orthonormal(hidden_size=16, seed=4, model_id="roundtrip")
    basis.valence_direction = basis.directions[0].copy()
    basis.metadata["note"] = "kept"
    path = tmp_path / "basis.npz"
    basis.save(path)
    loaded = EmotionBasis.load(path)
    assert loaded.names == basis.names
    assert loaded.model_id == "roundtrip"
    assert np.allclose(loaded.directions, basis.directions)
    assert np.allclose(loaded.valence_direction, basis.valence_direction)
    assert loaded.metadata["note"] == "kept"
    # Geometry survives the file.
    assert np.allclose(loaded.gram, basis.gram, atol=1e-8)
