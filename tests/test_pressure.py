"""Analytical checks for the pressure field. No models, no downloads."""

import numpy as np
import pytest

from vitalis.basis import EmotionBasis
from vitalis.channels import timing_for
from vitalis.config import VitalisConfig
from vitalis.pressure import PressureField, conflict_energy, unnamed_pressure


def _solo(name: str) -> EmotionBasis:
    direction = np.zeros((1, 4), dtype=np.float64)
    direction[0, 0] = 1.0
    return EmotionBasis(
        names=(name,),
        directions=direction,
        projection_scale=np.ones(1),
        baseline=np.zeros(4),
        residual_rms=0.5,
        layer=0,
        model_id="solo",
    )


def test_pressure_decays_by_half_each_half_life():
    basis = _solo("joy")
    field = PressureField(basis, VitalisConfig(pressure_half_life_s=5.0))
    field.impulse(2.5 * basis.directions[0])
    initial = field.P.copy()
    field.elapse(5.0)
    assert np.allclose(field.P, 0.5 * initial, atol=1e-9)
    field.elapse(5.0)
    assert np.allclose(field.P, 0.25 * initial, atol=1e-9)


def test_onset_tracks_a_constant_drive_exactly():
    basis = _solo("fear")
    field = PressureField(
        basis,
        VitalisConfig(pressure_half_life_s=1e12, beta=1.0, inhibition=0.0),
    )
    target = 0.5
    field.impulse(np.arctanh(target) * basis.directions[0])
    elapsed = 0.5
    field.elapse(elapsed)
    tau = timing_for("fear").onset_s
    expected = target * (1.0 - np.exp(-elapsed / tau))
    assert field.a[0] == pytest.approx(expected, abs=1e-8)


def test_dropoff_is_exponential_once_pressure_is_gone():
    basis = _solo("sadness")
    field = PressureField(basis, VitalisConfig(inhibition=0.0))
    field.a[0] = 0.8
    field.elapse(3.0)
    tau = timing_for("sadness").decay_s
    assert field.a[0] == pytest.approx(0.8 * np.exp(-3.0 / tau), abs=1e-8)


def test_fear_onsets_faster_and_sadness_outlasts_it():
    def level(name: str, seconds: float) -> float:
        field = PressureField(_solo(name), VitalisConfig(inhibition=0.0))
        field.impulse(1.6 * field.directions[0])
        field.elapse(seconds)
        return float(field.a[0])

    assert level("fear", 0.4) > level("sadness", 0.4) + 0.15
    assert level("sadness", 20.0) > level("fear", 20.0) + 0.15


def test_mood_lags_a_spike_and_outlasts_the_drop():
    basis = _solo("joy")
    field = PressureField(
        basis,
        VitalisConfig(pressure_half_life_s=1e12, beta=1.0, inhibition=0.0, mood_tau_s=20.0),
    )
    target = 0.5
    field.a[0] = target
    field.impulse(np.arctanh(target) * basis.directions[0])
    field.elapse(4.0)
    expected_mood = target * (1.0 - np.exp(-4.0 / 20.0))
    assert field.a[0] == pytest.approx(target, abs=1e-6)
    assert field.m[0] == pytest.approx(expected_mood, abs=1e-6)
    assert field.m[0] < field.a[0]

    field.P[:] = 0.0
    field.a[0] = 0.8
    field.m[0] = 0.8
    field.elapse(10.0)
    assert field.m[0] > field.a[0]


def test_blend_is_a_convex_combination():
    basis = _solo("calm")
    field = PressureField(basis, VitalisConfig(mood_weight=0.35))
    field.a[0] = 0.2
    field.m[0] = 0.8
    assert field.blend_coords()[0] == pytest.approx(0.65 * 0.2 + 0.35 * 0.8)


def test_imperfect_opposition_conflicts_and_perfect_opposition_does_not():
    angled = EmotionBasis.angled_pair(120.0)
    both = PressureField(angled, VitalisConfig(inhibition=0.0, pressure_half_life_s=1e12, beta=1.0))
    both.impulse(1.3 * (angled.directions[0] + angled.directions[1]))
    both.elapse(2.0)
    assert both.a[0] > 0.2 and both.a[1] > 0.2
    assert both.conflict() > 0.05

    opposite = EmotionBasis.angled_pair(180.0)
    one = PressureField(opposite, VitalisConfig(inhibition=0.0, pressure_half_life_s=1e12, beta=1.0))
    one.impulse(1.6 * opposite.directions[0])
    one.elapse(1.0)
    assert one.a[0] > 0.2
    assert one.a[1] < 0.0
    assert one.conflict() == pytest.approx(0.0, abs=1e-12)


def test_inhibition_pulls_down_coactive_opponents():
    """Held at a constant drive, inhibition is the only thing that moves ``a``.

    The drive is chosen so ``tanh(β u) = 0.6`` on both channels. With κ = 0 the
    state stays at 0.6. With κ > 0 each positive channel suppresses the other,
    and both end lower. A negative coordinate does not excite its opposite;
    that rectification is what keeps the coupling an inhibition.
    """
    angled = EmotionBasis.angled_pair(120.0)

    def held(kappa: float) -> np.ndarray:
        field = PressureField(
            angled,
            VitalisConfig(inhibition=kappa, pressure_half_life_s=1e12, beta=1.0),
        )
        target = 0.6
        load = float(np.arctanh(target))
        # P = load_1 e_1 + load_2 e_2, so the least-squares coordinate is `load`
        # even though the directions are not orthogonal.
        field.P = np.array([load, load]) @ angled.directions
        field.a[:] = target
        field.elapse(0.5)
        return field.a.copy()

    free = held(0.0)
    inhibited = held(1.5)
    assert np.allclose(free, 0.6, atol=1e-6)
    assert inhibited[0] < 0.6 - 0.01
    assert inhibited[1] < 0.6 - 0.01
    assert conflict_energy(np.maximum(inhibited, 0.0), angled.gram) < conflict_energy(
        free, angled.gram
    )


def test_unnamed_pressure_is_the_leftover_orthogonal_component():
    basis = EmotionBasis.orthonormal(names=("joy", "fear"), hidden_size=4, seed=0)
    orthogonal = np.zeros(4)
    # A vector orthogonal to both directions.
    span = basis.directions.T
    guess = np.array([0.2, -0.4, 0.7, 0.1])
    coef, *_ = np.linalg.lstsq(span, guess, rcond=None)
    orthogonal = guess - span @ coef
    orthogonal = orthogonal / np.linalg.norm(orthogonal)
    pressure = 0.7 * basis.directions[0] + 1.4 * orthogonal
    assert unnamed_pressure(pressure, basis.directions) == pytest.approx(1.4, abs=1e-8)


def test_channel_timescales_match_the_design():
    assert timing_for("fear").onset_s < timing_for("sadness").onset_s
    assert timing_for("surprise").decay_s < timing_for("sadness").decay_s
    assert timing_for("calm").decay_s > timing_for("anger").decay_s
