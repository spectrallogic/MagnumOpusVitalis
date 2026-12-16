"""Estimate a decay time constant from a recorded coordinate.

This is the usable piece of the old organism's ``fit_dynamics``: an AR(1)
reading of a series the overlay has actually produced. It does not invent a
biological onset rate. Given samples spaced by ``dt``,

    x_{t+1} ≈ ρ x_t + noise,    ρ = exp(-dt / τ),    τ = -dt / log(ρ)

Returns ``None`` when the series is too short, flat, or not positively
autocorrelated — better no estimate than a confident one.
"""

from __future__ import annotations

import math

import numpy as np


def estimate_decay_tau(series, dt: float, min_samples: int = 24) -> float | None:
    x = np.asarray(series, dtype=np.float64).reshape(-1)
    dt = float(dt)
    if x.size < min_samples or dt <= 0:
        return None
    x = x - x.mean()
    c0 = float(np.dot(x, x) / x.size)
    if c0 < 1e-12:
        return None
    c1 = float(np.dot(x[:-1], x[1:]) / (x.size - 1))
    rho = c1 / c0
    if not np.isfinite(rho) or rho <= 0.05 or rho >= 0.999:
        return None
    return float(-dt / math.log(rho))
