"""Activation addition on one transformer block.

The hook adds a vector of width ``hidden`` to the block output, broadcast
across batch and time. That is the intervention used by activation addition
and contrastive activation addition: the same site is read at extraction and
written at generation, so the basis and the steer live in one space.

Block output, not ``output_hidden_states``, is the boundary. Hugging Face's
``hidden_states[0]`` is the embedding, and the final entry can include a
final norm. A forward hook does not have that ambiguity. The previous engine
learned this the hard way; the hook keeps the lesson and drops the
multi-layer span and the live provider thread.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


_BLOCK_PATHS = (
    "transformer.h",          # GPT-2, GPT-J, Bloom
    "model.layers",           # Llama, Mistral, Qwen, Gemma, Phi-3
    "gpt_neox.layers",        # GPT-NeoX, Pythia
    "transformer.layers",     # some encoder-decoder stacks
    "model.decoder.layers",   # OPT, depending on wrapping
    "model.model.decoder.layers",
)


def _walk(module: nn.Module, path: str) -> Any:
    current: Any = module
    for part in path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


def _looks_like_block(module: nn.Module) -> bool:
    return any(hasattr(module, name) for name in ("self_attn", "attn", "attention", "mixer"))


def find_transformer_blocks(model: nn.Module) -> nn.ModuleList:
    """Return the ``ModuleList`` of transformer blocks for a causal LM.

    Known layouts are tried first. If a future architecture is not on that
    list, the fallback is the longest ``ModuleList`` whose children look like
    attention blocks. That is still a heuristic; an unknown host should
    implement ``encode`` / ``generate`` itself rather than depend on it.
    """
    for path in _BLOCK_PATHS:
        found = _walk(model, path)
        if isinstance(found, nn.ModuleList) and len(found) > 0:
            return found
    best: nn.ModuleList | None = None
    for module in model.modules():
        if not isinstance(module, nn.ModuleList) or len(module) < 2:
            continue
        if not _looks_like_block(module[0]):
            continue
        if best is None or len(module) > len(best):
            best = module
    if best is None:
        raise ValueError(
            "Could not find transformer blocks on this model. "
            "Known paths: " + ", ".join(_BLOCK_PATHS) + ". "
            "Wrap the model in a host that implements encode() and generate()."
        )
    return best


def _hidden_of(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, tuple):
        if not output or not isinstance(output[0], torch.Tensor):
            raise TypeError("block tuple does not start with a hidden-state tensor")
        return output[0]
    if hasattr(output, "keys"):
        key = next(iter(output.keys()))
        value = output[key]
        if isinstance(value, torch.Tensor):
            return value
    raise TypeError(f"unsupported block output type: {type(output).__name__}")


def _replace_hidden(output: Any, hidden: torch.Tensor) -> Any:
    if isinstance(output, torch.Tensor):
        return hidden
    if isinstance(output, tuple):
        return (hidden,) + output[1:]
    if hasattr(output, "keys"):
        key = next(iter(output.keys()))
        output[key] = hidden
        return output
    raise TypeError(f"unsupported block output type: {type(output).__name__}")


class SteeringHook:
    """Adds ``delta`` (shape ``[hidden]``) to one block's output while set."""

    def __init__(self) -> None:
        self.delta: torch.Tensor | None = None
        self._handle: torch.utils.hooks.RemovableHandle | None = None
        self.layer: int | None = None

    def attach(self, model: nn.Module, layer: int) -> "SteeringHook":
        self.close()
        blocks = find_transformer_blocks(model)
        if not 0 <= int(layer) < len(blocks):
            raise ValueError(f"layer {layer} is outside 0..{len(blocks) - 1}")
        self.layer = int(layer)
        self._handle = blocks[self.layer].register_forward_hook(self._hook)
        return self

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def _hook(self, module: nn.Module, inputs: Any, output: Any) -> Any:
        if self.delta is None:
            return output
        hidden = _hidden_of(output)
        delta = self.delta.to(device=hidden.device, dtype=hidden.dtype)
        view = [1] * (hidden.ndim - 1) + [-1]
        return _replace_hidden(output, hidden + delta.view(*view))
