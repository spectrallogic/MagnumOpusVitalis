"""Turn a host hidden state into a force in the emotion subspace.

The host has already done the reading. We only ask how the centered hidden
state projects onto the extracted directions, in units of the scale measured
at extraction (a typical emotional prompt lands near 1). The force applied
to the pressure field is that coordinate vector reconstructed in latent
space, times ``appraisal_gain``.

Content orthogonal to every emotion direction does not move the pressure
field directly. It still becomes the memory key and the subconscious's
context, so topic and feeling are not the same vector.
"""

from __future__ import annotations

import numpy as np

from vitalis.basis import EmotionBasis


def appraise(
    hidden: np.ndarray,
    basis: EmotionBasis,
    gain: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(force [d], coordinates z [k])``.

    ``z_i ≈ 1`` means "about as aligned with emotion i as the prompts that
    defined that direction." Coordinates are clipped so a single pathological
    hidden state cannot kick the field without bound; ``tanh`` inside the
    field saturates the rest.
    """
    h = np.asarray(hidden, dtype=np.float64).reshape(-1)
    if h.shape != (basis.hidden_size,):
        raise ValueError(
            f"hidden width {h.shape[0]} != basis hidden size {basis.hidden_size}"
        )
    centered = h - basis.baseline
    raw = basis.directions @ centered
    z = raw / basis.projection_scale
    z = np.clip(z, -4.0, 4.0)
    force = float(gain) * (z @ basis.directions)
    return force, z
