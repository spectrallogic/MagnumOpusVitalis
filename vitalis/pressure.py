"""Emotion as pressure in the host model's latent space.

Continuous picture
------------------
``P(t)`` is a vector in the same ``R^d`` as the host's hidden state. Events,
recalled memories, and subconscious thoughts apply forces. Pressure dissipates:

    dP/dt = -γ P + F(t)

The load is the least-squares coordinate of ``P`` on the basis,
``u = G⁺ E P``. On an orthonormal basis that is ``<P, e_i>``. When directions
overlap, a shared component is split across them instead of being claimed by
every channel. The momentary feeling ``a_i`` does not copy that load. It
tracks a saturating reading of it, quickly on the way up and on its own
clock on the way down:

    s_i = tanh(β u_i)
    da_i/dt = (s_i - a_i) / τ_i(s_i, a_i) + (W max(a, 0))_i
    τ_i = onset_i    if s_i > a_i
          decay_i    otherwise

``W`` is lateral inhibition taken from the host geometry. ``G_ij = <e_i, e_j>``.

    W_ij = -κ max(0, -G_ij)    for i ≠ j, else 0
    da_i/dt includes (W max(a, 0))_i

Only a *positive* activation inhibits its opponents. A negative coordinate
means pressure against that named direction; it must not excite the other
channel (a negative times a negative weight would). Exactly opposite
directions (G = -1) cannot both carry a positive load, so they do not fake
a conflict. Imperfect opposition does.

Mood ``m`` is a slow leaky reading of momentary emotion:

    dm/dt = (a - m) / τ_mood

The vector that steers the host is the convex blend

    c = (1 - ω) a + ω m
    v = Σ_i c_i e_i

so a spike is mostly momentary, and what remains after the spike fades is mood.

Integration
-----------
Pressure decay is the exact exponential. While the drive ``s`` is frozen over a
substep, each channel's chase of ``s`` is the exact exponential too. Inhibition
is an explicit Euler term, which is why substeps stay short. Large ``elapse``
calls just take more substeps; a simulated hour is still a small CPU loop
because the state is a handful of vectors, not a network.
"""

from __future__ import annotations

import math

import numpy as np

from vitalis.basis import EmotionBasis
from vitalis.channels import timing_arrays
from vitalis.config import VitalisConfig


def inhibition_matrix(gram: np.ndarray, kappa: float) -> np.ndarray:
    opposed = np.maximum(0.0, -np.asarray(gram, dtype=np.float64))
    np.fill_diagonal(opposed, 0.0)
    return -float(kappa) * opposed


def conflict_energy(emotion: np.ndarray, gram: np.ndarray) -> float:
    """Co-activation of geometrically opposed channels.

    ``sum_{i<j} max(0, -G_ij) max(0, a_i) max(0, a_j)``.
    Negative coordinates mean pressure *against* a named direction, not a
    second feeling, so they do not count as conflict.
    """
    pos = np.maximum(np.asarray(emotion, dtype=np.float64), 0.0)
    opposed = np.maximum(0.0, -np.asarray(gram, dtype=np.float64))
    np.fill_diagonal(opposed, 0.0)
    pair = np.outer(pos, pos) * opposed
    return float(np.triu(pair, k=1).sum())


def unnamed_pressure(pressure: np.ndarray, directions: np.ndarray) -> float:
    """Norm of the part of P that no named emotion direction can explain."""
    coef, *_ = np.linalg.lstsq(directions.T, pressure, rcond=None)
    recon = coef @ directions
    return float(np.linalg.norm(pressure - recon))


class PressureField:
    """Latent pressure, momentary emotion, and mood for one basis."""

    def __init__(self, basis: EmotionBasis, config: VitalisConfig | None = None):
        self.basis = basis
        self.config = config or VitalisConfig()
        cfg = self.config
        self.gamma = math.log(2.0) / float(cfg.pressure_half_life_s)
        self.beta = float(cfg.beta)
        self.mood_weight = float(cfg.mood_weight)
        self.tau_m = float(cfg.mood_tau_s)
        self.substep = float(cfg.substep_s)
        if self.substep <= 0:
            raise ValueError("substep_s must be positive")
        self.onset, self.decay, self.valence_prior = timing_arrays(basis.names)
        self.W = inhibition_matrix(basis.gram, cfg.inhibition)
        # u = G⁺ (E P). Pseudoinverse so a perfectly opposed pair (singular G)
        # still has a minimum-norm coordinate instead of failing.
        self._gram_pinv = np.linalg.pinv(basis.gram)
        d = basis.hidden_size
        k = basis.k
        self.P = np.zeros(d, dtype=np.float64)
        self.a = np.zeros(k, dtype=np.float64)
        self.m = np.zeros(k, dtype=np.float64)
        self.t = 0.0

    @property
    def directions(self) -> np.ndarray:
        return self.basis.directions

    def impulse(self, force: np.ndarray) -> None:
        """Add an instantaneous force in latent space (a Dirac kick to P)."""
        force = np.asarray(force, dtype=np.float64).reshape(-1)
        if force.shape != self.P.shape:
            raise ValueError(
                f"force width {force.shape[0]} != hidden size {self.P.shape[0]}"
            )
        self.P = self.P + force

    def elapse(self, dt: float) -> None:
        """Advance the field by ``dt`` seconds. ``dt == 0`` is a no-op."""
        dt = float(dt)
        if dt < 0:
            raise ValueError("dt must be non-negative")
        if dt == 0.0:
            return
        n = max(1, int(math.ceil(dt / self.substep)))
        h = dt / n
        half = math.exp(-self.gamma * h / 2.0)
        mood_keep = math.exp(-h / self.tau_m)
        for _ in range(n):
            self.P *= half
            drive = np.tanh(self.beta * self.coordinates(self.P))
            tau = np.where(drive > self.a, self.onset, self.decay)
            self.a = drive + (self.a - drive) * np.exp(-h / tau)
            # Rectified: only felt (positive) emotions inhibit their opponents.
            self.a = self.a + h * (self.W @ np.maximum(self.a, 0.0))
            np.clip(self.a, -1.5, 1.5, out=self.a)
            self.m = self.a + (self.m - self.a) * mood_keep
            np.clip(self.m, -1.5, 1.5, out=self.m)
            self.P *= half
        self.t += dt

    def coordinates(self, vector: np.ndarray) -> np.ndarray:
        """Least-squares emotion coordinates of a latent vector."""
        return self._gram_pinv @ (self.directions @ vector)

    def loads(self) -> np.ndarray:
        """Emotion coordinates of the current pressure."""
        return self.coordinates(self.P)

    def blend_coords(self) -> np.ndarray:
        w = self.mood_weight
        return (1.0 - w) * self.a + w * self.m

    def emotion_latent(self) -> np.ndarray:
        return self.a @ self.directions

    def mood_latent(self) -> np.ndarray:
        return self.m @ self.directions

    def blend_latent(self) -> np.ndarray:
        return self.blend_coords() @ self.directions

    def conflict(self) -> float:
        return conflict_energy(self.a, self.basis.gram)

    def unnamed(self) -> float:
        return unnamed_pressure(self.P, self.directions)

    def intensity(self) -> float:
        return float(np.linalg.norm(self.a))

    def valence(self) -> float:
        """Signed pleasantness of the momentary state.

        Prefers the extracted valence direction. Falls back to the channel
        priors dotted with ``a`` when extraction did not produce one.
        """
        if self.basis.valence_direction is not None:
            return float(self.emotion_latent() @ self.basis.valence_direction)
        return float(self.a @ self.valence_prior)
