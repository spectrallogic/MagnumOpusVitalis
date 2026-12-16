"""Vitalis: a small latent-space inner life for a frozen language model.

The overlay does not train the host and does not claim the host feels.
It keeps a pressure field in the host's hidden space, a memory that fades
unless it mattered, and a subconscious that proposes vectors. Those vectors
are added to one transformer block during generation.
"""

from vitalis.basis import EmotionBasis
from vitalis.config import VitalisConfig
from vitalis.engine import Vitalis

__version__ = "0.2.0"
__all__ = ["EmotionBasis", "Vitalis", "VitalisConfig", "__version__"]
