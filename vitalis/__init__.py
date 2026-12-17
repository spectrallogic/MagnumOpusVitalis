"""Vitalis: one latent-space add-on for a frozen language model.

The add-on does not train the host and does not claim the host feels.
Emotion is pressure in the host's hidden space. That pressure runs through
a layered subconscious (substrate, futures, filters, surfacing). The one or
two thoughts that surface, together with the feeling, are written back
through a gate that starts at zero.
"""

from vitalis.basis import EmotionBasis
from vitalis.config import VitalisConfig
from vitalis.engine import Vitalis

__version__ = "0.3.0"
__all__ = ["EmotionBasis", "Vitalis", "VitalisConfig", "__version__"]
