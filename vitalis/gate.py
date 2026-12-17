"""Last-hidden write gate for a frozen causal LM.

The add-on reads the host and writes one vector back. It does not train
the host.

Reads, both frozen:

- Early layer: a Gaussian matrix, QR-reduced so its columns are orthonormal,
  then stored as a buffer. No gradient.
- Mid layer: the same kind of frozen map. A thin per-model adapter only
  chooses which block is early, mid, and last. The maps themselves are
  the same code at every hidden size.

Write:

- A correction Linear(2 * tap, hidden) whose weight is initialized at 0.
- A scalar gate, initialized at 0, multiplying an RMSNorm of the proposal
  and the RMS of the hidden state being written:

      h <- h + gate * RMS(h) * RMSNorm(life + correction(early, mid))

  At initialization the correction is 0 and the gate is 0, so the write
  hook returns the block output unchanged. Opening the gate, or taking a
  gradient step on it, is what lets the life steer.

``life`` is one vector: the emotional blend, the surfaced thoughts, and
the recalled memories, already added together by ``Vitalis.steering_delta``.
The conscious model never sees the candidates that were pruned. Only this
vector is written, and only through the gate.

The 0.18 opening used by ``chat`` and ``demo --model`` is the same
engineering fraction the mid-block coefficient used. It is not a weight
trained on a corpus. ``fit_write_gate`` is the training step, and it is
what the tests run.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


def calibrated_gate(hidden_size: int, fraction: float = 0.18) -> float:
    """Scalar gate whose write has RMS ``fraction`` times the hidden state's RMS.

    The proposal is RMS-normalized, so its own RMS is 1. Multiplying by
    ``RMS(h)`` puts the write in the units of the activation it is added
    to, and the gate is then the fraction of that activation. ``hidden_size``
    is accepted so a caller can pass the host width; the fraction does not
    grow with width, because the RMS already carries the scale. A gate of
    0.18 is the same engineering choice as the old 0.18 residual fraction.
    It is not a trained weight.
    """
    del hidden_size
    return float(fraction)


@dataclass(frozen=True)
class ModelAdapter:
    """Which blocks a given host exposes. The module code does not change."""

    hidden_size: int
    n_layers: int
    early_layer: int
    mid_layer: int
    write_layer: int
    tap_dim: int = 16

    @staticmethod
    def infer(
        hidden_size: int,
        n_layers: int,
        mid_layer: int | None = None,
        tap_dim: int = 16,
    ) -> "ModelAdapter":
        if n_layers < 1:
            raise ValueError("a model needs at least one block")
        early = 0
        mid = n_layers // 2 if mid_layer is None else int(mid_layer)
        write = n_layers - 1
        tap_dim = max(1, min(int(tap_dim), int(hidden_size)))
        mid = min(max(mid, 0), write)
        if mid == write and write > 0:
            mid = write - 1
        if mid == early and n_layers > 2:
            mid = 1
        return ModelAdapter(
            hidden_size=int(hidden_size),
            n_layers=int(n_layers),
            early_layer=early,
            mid_layer=mid,
            write_layer=write,
            tap_dim=int(tap_dim),
        )


def _torch():
    import torch

    return torch


def _orthonormal_columns(hidden: int, tap: int, seed: int, stream: int) -> np.ndarray:
    rng = np.random.default_rng((int(seed) + 1) * 10007 + int(stream))
    raw = rng.normal(size=(int(hidden), int(tap))).astype(np.float64)
    q, _ = np.linalg.qr(raw, mode="reduced")
    return np.ascontiguousarray(q[:, :tap].astype(np.float32))


class LifeWrite:
    """Built lazily so importing this module does not require torch.

    ``build`` returns an ``nn.Module``. The class itself stays a plain
    factory so the rest of Vitalis can import the gate math without a
    GPU stack.
    """

    @staticmethod
    def build(adapter: ModelAdapter, seed: int = 0):
        torch = _torch()
        import torch.nn as nn

        class _Module(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                early = _orthonormal_columns(adapter.hidden_size, adapter.tap_dim, seed, 1)
                mid = _orthonormal_columns(adapter.hidden_size, adapter.tap_dim, seed, 2)
                self.register_buffer("early_R", torch.from_numpy(early))
                self.register_buffer("mid_W", torch.from_numpy(mid))
                self.correct = nn.Linear(adapter.tap_dim * 2, adapter.hidden_size, bias=False)
                nn.init.zeros_(self.correct.weight)
                self.gate = nn.Parameter(torch.zeros(()))
                self.eps = 1e-6

            def forward(self, hidden, life, early, mid):
                # hidden, early, mid: (B, T, H). life: (H,).
                early_r = self.early_R.to(dtype=hidden.dtype)
                mid_w = self.mid_W.to(dtype=hidden.dtype)
                early_code = early.to(dtype=hidden.dtype) @ early_r
                mid_code = mid.to(dtype=hidden.dtype) @ mid_w
                correction = self.correct(torch.cat([early_code, mid_code], dim=-1))
                direction = life.to(device=hidden.device, dtype=hidden.dtype).reshape(-1)
                direction = direction / direction.norm().clamp_min(self.eps)
                view = [1] * (hidden.ndim - 1) + [-1]
                direction = direction.view(*view) + correction
                proposal_rms = direction.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
                normed = direction / proposal_rms
                # RMS of the state being written. Detach so the gate learns
                # a scale against the frozen activation, not a moving target
                # inside the same addition.
                rms = hidden.detach().pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
                return hidden + self.gate * rms * normed

        return _Module()


class GatedWriter:
    """Forward hooks: read early and mid, write the last block output."""

    def __init__(self, module, adapter: ModelAdapter) -> None:
        self.module = module
        self.adapter = adapter
        self.enabled = True
        self.life = None  # torch tensor (H,) or None
        self.handles: list[Any] = []
        self.written = None
        self._early = None
        self._mid = None

    @classmethod
    def attach(cls, model, adapter: ModelAdapter) -> "GatedWriter":
        from vitalis.steering import find_transformer_blocks

        blocks = find_transformer_blocks(model)
        if adapter.write_layer >= len(blocks):
            raise ValueError(
                f"write layer {adapter.write_layer} is outside 0..{len(blocks) - 1}"
            )
        writer = cls(LifeWrite.build(adapter), adapter)
        writer.handles.append(blocks[adapter.early_layer].register_forward_hook(writer._read_early))
        if adapter.mid_layer != adapter.early_layer:
            writer.handles.append(blocks[adapter.mid_layer].register_forward_hook(writer._read_mid))
        writer.handles.append(blocks[adapter.write_layer].register_forward_hook(writer._write))
        return writer

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def set_life(self, vector) -> None:
        torch = _torch()
        if vector is None:
            self.life = None
            return
        array = np.asarray(vector, dtype=np.float32).reshape(-1)
        self.life = torch.from_numpy(np.ascontiguousarray(array))

    def push(self, vector):
        """Enable the write for ``vector``, or suspend it when ``vector`` is None."""
        token = (self.enabled, self.life)
        if vector is None:
            self.enabled = False
        else:
            self.enabled = True
            self.set_life(vector)
        return token

    def pop(self, token) -> None:
        self.enabled, self.life = token

    def parameters(self):
        return [self.module.gate, self.module.correct.weight]

    # ------------------------------------------------------------------
    def _hidden(self, output):
        from vitalis.steering import _hidden_of

        return _hidden_of(output)

    def _replace(self, output, hidden):
        from vitalis.steering import _replace_hidden

        return _replace_hidden(output, hidden)

    def _read_early(self, module, inputs, output):
        del module, inputs
        if self.enabled:
            self._early = self._hidden(output).detach()
        return output

    def _read_mid(self, module, inputs, output):
        del module, inputs
        if self.enabled:
            self._mid = self._hidden(output).detach()
        return output

    def _identity(self) -> bool:
        torch = _torch()
        if torch.is_grad_enabled():
            # A zero gate still has to stay in the graph so a training step
            # can open it. Short-circuiting here would make the loss a constant.
            return False
        gate0 = float(self.module.gate.detach().abs().item()) == 0.0
        weight0 = bool(torch.all(self.module.correct.weight.detach() == 0).item())
        return gate0 and weight0

    def _write(self, module, inputs, output):
        del module, inputs
        if not self.enabled or self._identity():
            self.written = self._hidden(output)
            return output
        torch = _torch()
        hidden = self._hidden(output)
        early = self._early if self._early is not None else torch.zeros_like(hidden)
        mid = self._mid if self._mid is not None else early
        if early.shape != hidden.shape:
            early = torch.zeros_like(hidden)
        if mid.shape != hidden.shape:
            mid = torch.zeros_like(hidden)
        if self.life is None:
            life = torch.zeros(hidden.shape[-1], device=hidden.device, dtype=hidden.dtype)
        else:
            life = self.life
        updated = self.module(hidden, life, early, mid)
        self.written = updated
        return self._replace(output, updated)


def attach_writer(host, *, tap_dim: int = 16, seed: int = 0, mid_layer: int | None = None) -> GatedWriter:
    """Install the gate on a ``TransformersHost`` and remember it there."""
    adapter = ModelAdapter.infer(
        host.hidden_size,
        host.num_layers,
        mid_layer=host.layer if mid_layer is None else mid_layer,
        tap_dim=tap_dim,
    )
    writer = GatedWriter.attach(host.model, adapter)
    host.writer = writer
    return writer


def attach_opened_gate(host, value: float | None, fraction: float = 0.18) -> str:
    """Install the gate. ``None`` opens it to ``fraction`` of the residual RMS.

    The parameter is created at 0 either way. A nonzero value is an opening
    of that parameter. It is not a weight fit on a corpus; ``fit_write_gate``
    is the training step.
    """
    writer = attach_writer(host)
    if value is None:
        opened = open_gate(writer, host.hidden_size, fraction)
        return (
            f"Write gate started at 0 and was opened to {opened:.3f} "
            f"({fraction:.2f} of the residual RMS at the last block). "
            "That opening is an engineering fraction, not a trained weight. "
            "Pass --gate 0 to leave it shut."
        )
    if float(value) == 0.0:
        return "Write gate left at 0. A nonzero life vector does not change the host."
    torch = _torch()
    with torch.no_grad():
        writer.module.gate.fill_(float(value))
    return f"Write gate set to {float(value):.3f}. It was initialized at 0."


def open_gate(writer: GatedWriter, hidden_size: int, fraction: float = 0.18) -> float:
    """Set the scalar to the calibrated fraction. The parameter started at 0."""
    torch = _torch()
    value = calibrated_gate(hidden_size, fraction)
    with torch.no_grad():
        writer.module.gate.fill_(value)
    return value


def fit_write_gate(model, writer: GatedWriter, batch: dict, target, *, steps: int = 8, lr: float = 0.15) -> dict:
    """Train the gate and the zero-init correction. The language model stays frozen.

    Loss is ``1 - cosine(last token, target)``. ``target`` is the life
    direction the gate is being asked to write. Returns the gate value and
    the cosine before and after.
    """
    torch = _torch()
    import torch.nn.functional as F

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    writer.module.gate.requires_grad_(True)
    writer.module.correct.weight.requires_grad_(True)
    target_t = target.detach().reshape(-1).float()
    target_t = target_t / target_t.norm().clamp_min(1e-6)
    writer.enabled = True
    writer.set_life(target_t.cpu().numpy())
    opt = torch.optim.Adam(writer.parameters(), lr=float(lr))

    def cosine() -> float:
        with torch.no_grad():
            model(**batch, use_cache=False)
            hidden = writer.written[:, -1, :].float()
            return float(F.cosine_similarity(hidden, target_t.to(hidden.device).expand_as(hidden), dim=-1).mean())

    before = cosine()
    last_loss = None
    for _ in range(int(steps)):
        opt.zero_grad(set_to_none=True)
        model(**batch, use_cache=False)
        hidden = writer.written[:, -1, :].float()
        loss = 1.0 - F.cosine_similarity(hidden, target_t.to(hidden.device).expand_as(hidden), dim=-1).mean()
        loss.backward()
        opt.step()
        last_loss = float(loss.detach())
    after = cosine()
    return {
        "gate": float(writer.module.gate.detach().item()),
        "cosine_before": before,
        "cosine_after": after,
        "loss": last_loss,
    }


def run_gate_demo(seed: int = 0) -> str:
    """Tiny random GPT-2, no download. Shows a shut gate and a trained one."""
    torch = _torch()
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(seed)
    config = GPT2Config(
        vocab_size=64,
        n_positions=32,
        n_embd=32,
        n_layer=4,
        n_head=4,
        n_inner=64,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = GPT2LMHeadModel(config).eval()
    adapter = ModelAdapter.infer(32, 4, mid_layer=2, tap_dim=8)
    writer = GatedWriter.attach(model, adapter)
    input_ids = torch.tensor([[1, 4, 9, 12, 7]])
    mask = torch.ones_like(input_ids)
    batch = {"input_ids": input_ids, "attention_mask": mask}
    life = np.linspace(-0.2, 0.4, 32).astype(np.float32)

    def logits(vector) -> "torch.Tensor":
        token = writer.push(vector)
        try:
            with torch.no_grad():
                out = model(**batch, use_cache=False)
            return out.logits.detach().float().cpu()
        finally:
            writer.pop(token)

    base = logits(None)
    shut = logits(life)
    gap = float((shut - base).abs().max())
    target = torch.zeros(32)
    target[3] = 1.0
    trained = fit_write_gate(model, writer, batch, target, steps=6, lr=0.2)
    lines = [
        "Write gate on a random 4-block GPT-2 (no checkpoint).",
        f"early block {adapter.early_layer}, mid {adapter.mid_layer}, write {adapter.write_layer}.",
        "Early and mid reads are frozen orthonormal maps. The correction weight and the gate start at 0.",
        f"max |logit change| with the gate shut, life vector nonzero: {gap:.3e}",
        (
            f"after 6 gradient steps on 1 - cosine(last hidden, target): "
            f"gate {trained['gate']:+.4f}, "
            f"cosine {trained['cosine_before']:+.3f} -> {trained['cosine_after']:+.3f}"
        ),
        "The language-model weights were frozen. Only the gate and the correction were stepped.",
    ]
    writer.close()
    return "\n".join(lines) + "\n"
