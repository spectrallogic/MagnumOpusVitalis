"""Named emotion channels and their readout timescales.

The *directions* of these channels are extracted from a host model (or planted
in tests). The timescales are engineering choices: how quickly each channel is
allowed to rise and fall once pressure along its direction changes. They are
not measurements of a nervous system, and they are not fitted personality.

Fear and surprise are fast. Sadness, calm, and affection are slow. Mood is
slower than every channel and lives on the pressure field, not here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ChannelTiming:
    """Onset and drop-off time constants, in seconds, plus a valence prior.

    ``valence_prior`` is used only when a basis has no extracted valence
    direction. It is a signed fallback in ``[-1, 1]``, not a finding.
    """

    onset_s: float
    decay_s: float
    valence_prior: float


# Order is the catalog order used by prompts, the demo, and planted bases.
CHANNEL_ORDER: tuple[str, ...] = (
    "joy",
    "sadness",
    "anger",
    "fear",
    "calm",
    "curiosity",
    "affection",
    "disgust",
    "surprise",
)


DEFAULT_TIMING: dict[str, ChannelTiming] = {
    "joy": ChannelTiming(0.80, 18.0, 0.80),
    "sadness": ChannelTiming(2.60, 42.0, -0.75),
    "anger": ChannelTiming(0.32, 13.0, -0.55),
    "fear": ChannelTiming(0.28, 7.0, -0.85),
    "calm": ChannelTiming(3.20, 50.0, 0.45),
    "curiosity": ChannelTiming(0.55, 16.0, 0.25),
    "affection": ChannelTiming(1.80, 44.0, 0.70),
    "disgust": ChannelTiming(0.38, 11.0, -0.65),
    "surprise": ChannelTiming(0.18, 4.5, 0.05),
}


_FALLBACK = ChannelTiming(1.0, 14.0, 0.0)


def timing_for(name: str) -> ChannelTiming:
    return DEFAULT_TIMING.get(name, _FALLBACK)


def timing_arrays(names: tuple[str, ...] | list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import numpy as np

    onset = np.array([timing_for(n).onset_s for n in names], dtype=np.float64)
    decay = np.array([timing_for(n).decay_s for n in names], dtype=np.float64)
    prior = np.array([timing_for(n).valence_prior for n in names], dtype=np.float64)
    return onset, decay, prior
