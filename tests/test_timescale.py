import numpy as np

from vitalis.timescale import estimate_decay_tau


def test_ar1_decay_constant_is_recovered():
    rng = np.random.default_rng(0)
    tau = 4.0
    dt = 0.5
    rho = np.exp(-dt / tau)
    series = [0.0]
    for _ in range(5000):
        series.append(rho * series[-1] + float(rng.normal(0.0, 1.0)))
    estimate = estimate_decay_tau(series, dt)
    assert estimate is not None
    assert abs(estimate - tau) / tau < 0.08


def test_flat_or_short_series_are_not_guessed():
    assert estimate_decay_tau([0.2] * 40, 0.5) is None
    assert estimate_decay_tau([0.1, 0.2, 0.0], 0.5) is None
    assert estimate_decay_tau(np.linspace(0.0, 1.0, 40), 0.0) is None
