"""Small vector helpers shared by the overlay. NumPy only."""

from __future__ import annotations

import numpy as np

_EPS = 1e-8


def as_vec(v, dim: int | None = None) -> np.ndarray:
    out = np.asarray(v, dtype=np.float64).reshape(-1)
    if dim is not None and out.shape != (dim,):
        raise ValueError(f"expected shape ({dim},), got {out.shape}")
    return out


def unit(v: np.ndarray, eps: float = _EPS) -> np.ndarray:
    x = np.asarray(v, dtype=np.float64)
    n = float(np.linalg.norm(x))
    if n < eps:
        return np.zeros_like(x, dtype=np.float64)
    return x / n


def cosine(a: np.ndarray, b: np.ndarray, eps: float = _EPS) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < eps or nb < eps:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def softmax(scores: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    z = np.asarray(scores, dtype=np.float64) * float(temperature)
    z = z - np.max(z)
    e = np.exp(z)
    total = float(e.sum())
    if total <= 0.0 or not np.isfinite(total):
        return np.full(e.shape, 1.0 / max(1, e.size))
    return e / total
