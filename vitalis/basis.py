"""Emotion basis: unit directions in a host model's hidden space.

A basis is the overlay's entire "model file". For a hidden size of 4096 and
nine emotions plus a valence axis and a neutral baseline, that is a few
hundred kilobytes. Loading one is a single ``npz`` read.

Directions are normalized and *not* orthogonalized. Their Gram matrix is the
host's geometry: which emotions the model itself treats as aligned or opposed.
Wiping that with Gram-Schmidt would throw away the part Alan asked the
overlay to use.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from vitalis.channels import CHANNEL_ORDER
from vitalis.mathutil import unit


BASIS_VERSION = 1


@dataclass
class EmotionBasis:
    names: tuple[str, ...]
    directions: np.ndarray  # (k, d), unit rows
    projection_scale: np.ndarray  # (k,) typical emotional projection
    baseline: np.ndarray  # (d,) mean neutral hidden state
    residual_rms: float
    layer: int
    model_id: str
    valence_direction: np.ndarray | None = None  # (d,) unit, or None
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.names = tuple(self.names)
        self.directions = np.asarray(self.directions, dtype=np.float64)
        if self.directions.ndim != 2:
            raise ValueError("directions must have shape (k, hidden)")
        norms = np.linalg.norm(self.directions, axis=1, keepdims=True)
        if np.any(norms < 1e-8):
            raise ValueError("emotion direction has ~zero length")
        self.directions = self.directions / norms
        self.k, self.hidden_size = self.directions.shape
        self.projection_scale = np.asarray(self.projection_scale, dtype=np.float64).reshape(-1)
        if self.projection_scale.shape != (self.k,):
            raise ValueError("projection_scale must have one entry per emotion")
        self.projection_scale = np.maximum(self.projection_scale, 1e-6)
        self.baseline = np.asarray(self.baseline, dtype=np.float64).reshape(-1)
        if self.baseline.shape != (self.hidden_size,):
            raise ValueError("baseline shape does not match hidden size")
        if self.valence_direction is not None:
            v = unit(np.asarray(self.valence_direction, dtype=np.float64).reshape(-1))
            if v.shape != (self.hidden_size,) or float(np.linalg.norm(v)) < 1e-8:
                raise ValueError("valence direction is missing or the wrong width")
            self.valence_direction = v
        self.residual_rms = float(self.residual_rms)
        self.layer = int(self.layer)
        self.gram = self.directions @ self.directions.T

    def index(self, name: str) -> int:
        try:
            return self.names.index(name)
        except ValueError as exc:
            raise KeyError(name) from exc

    def valence_priors(self) -> np.ndarray:
        from vitalis.channels import timing_for

        return np.array([timing_for(n).valence_prior for n in self.names], dtype=np.float64)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        valence = (
            self.valence_direction
            if self.valence_direction is not None
            else np.zeros(0, dtype=np.float64)
        )
        meta = dict(self.metadata)
        meta["version"] = BASIS_VERSION
        np.savez_compressed(
            path,
            directions=self.directions,
            projection_scale=self.projection_scale,
            baseline=self.baseline,
            valence=valence,
            residual_rms=np.asarray([self.residual_rms], dtype=np.float64),
            layer=np.asarray([self.layer], dtype=np.int64),
            names=np.asarray(self.names),
            model_id=np.asarray(self.model_id),
            metadata=np.asarray(json.dumps(meta)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "EmotionBasis":
        with np.load(path, allow_pickle=False) as data:
            valence = np.asarray(data["valence"], dtype=np.float64)
            meta = json.loads(str(data["metadata"]))
            version = int(meta.get("version", 0))
            if version != BASIS_VERSION:
                raise ValueError(
                    f"basis file version is {version}, this build reads {BASIS_VERSION}"
                )
            return cls(
                names=tuple(str(n) for n in data["names"].tolist()),
                directions=np.asarray(data["directions"], dtype=np.float64),
                projection_scale=np.asarray(data["projection_scale"], dtype=np.float64),
                baseline=np.asarray(data["baseline"], dtype=np.float64),
                residual_rms=float(np.asarray(data["residual_rms"]).reshape(-1)[0]),
                layer=int(np.asarray(data["layer"]).reshape(-1)[0]),
                model_id=str(np.asarray(data["model_id"])),
                valence_direction=None if valence.size == 0 else valence,
                metadata=meta,
            )

    @classmethod
    def orthonormal(
        cls,
        names: tuple[str, ...] | list[str] | None = None,
        hidden_size: int = 32,
        *,
        seed: int = 0,
        model_id: str = "orthonormal",
        layer: int = 0,
        residual_rms: float | None = None,
    ) -> "EmotionBasis":
        """Planted basis whose directions are orthonormal.

        Useful for tests and for the mechanism demo, where each channel
        should move on its own so the transcript is readable. A real extracted
        basis is almost never orthonormal; that is the point of extraction.
        """
        names = tuple(names or CHANNEL_ORDER)
        if hidden_size < len(names):
            raise ValueError("hidden_size must be at least the number of emotions")
        rng = np.random.default_rng(seed)
        raw = rng.normal(size=(hidden_size, len(names)))
        q, _ = np.linalg.qr(raw)
        directions = q[:, : len(names)].T.copy()
        for i in range(len(names)):
            pivot = int(np.argmax(np.abs(directions[i])))
            if directions[i, pivot] < 0:
                directions[i] *= -1
        if residual_rms is None:
            residual_rms = 1.0 / np.sqrt(hidden_size)
        return cls(
            names=names,
            directions=directions,
            projection_scale=np.ones(len(names), dtype=np.float64),
            baseline=np.zeros(hidden_size, dtype=np.float64),
            residual_rms=float(residual_rms),
            layer=layer,
            model_id=model_id,
            metadata={"planted": True, "geometry": "orthonormal"},
        )

    @classmethod
    def angled_pair(
        cls,
        angle_deg: float,
        *,
        hidden_size: int = 4,
        names: tuple[str, str] = ("joy", "sadness"),
        model_id: str = "angled-pair",
    ) -> "EmotionBasis":
        """Two unit directions separated by ``angle_deg`` in a plane.

        180° is perfect opposition (they cannot both be positive). 120° is
        the angle used to demonstrate conflict: cosine is -0.5, and a stimulus
        along their bisector loads both channels.
        """
        if hidden_size < 2:
            raise ValueError("angled pair needs hidden_size >= 2")
        theta = np.deg2rad(angle_deg)
        e1 = np.zeros(hidden_size, dtype=np.float64)
        e2 = np.zeros(hidden_size, dtype=np.float64)
        e1[0] = 1.0
        e2[0] = np.cos(theta)
        e2[1] = np.sin(theta)
        directions = np.stack([e1, unit(e2)], axis=0)
        return cls(
            names=names,
            directions=directions,
            projection_scale=np.ones(2, dtype=np.float64),
            baseline=np.zeros(hidden_size, dtype=np.float64),
            residual_rms=1.0 / np.sqrt(hidden_size),
            layer=0,
            model_id=model_id,
            metadata={"planted": True, "angle_deg": angle_deg},
        )
