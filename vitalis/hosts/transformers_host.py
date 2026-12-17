"""Hugging Face causal language models as Vitalis hosts.

One class covers the usual decoder families (Llama, Qwen, Mistral, Gemma,
GPT-2, Pythia, OPT) by locating their block list. The overlay never writes
the model's weights. It reads a block output and, during generation, adds
one steering vector there.

Loading the host is the slow part. The emotion basis is a separate cache.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from vitalis.steering import SteeringHook, find_transformer_blocks


def _torch():
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - exercised only without torch
        raise ImportError(
            "The transformers host needs PyTorch. Install with: pip install 'magnum-opus-vitalis[host]'"
        ) from exc
    return torch


class TransformersHost:
    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        model_id: str,
        layer: int | None = None,
        layer_fraction: float = 0.62,
        max_length: int = 512,
    ) -> None:
        torch = _torch()
        self.model = model
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.max_length = int(max_length)
        if getattr(self.tokenizer, "pad_token", None) is None and getattr(self.tokenizer, "eos_token", None) is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model.eval()
        self.blocks = find_transformer_blocks(model)
        self.num_layers = len(self.blocks)
        if layer is None:
            layer = int(round(layer_fraction * (self.num_layers - 1)))
        if not 0 <= int(layer) < self.num_layers:
            raise ValueError(f"layer {layer} is outside 0..{self.num_layers - 1}")
        self.layer = int(layer)
        probe = self.blocks[self.layer]
        # Hidden size: prefer config, fall back to a tiny forward later.
        hidden = getattr(getattr(model, "config", None), "hidden_size", None)
        if hidden is None:
            hidden = getattr(getattr(model, "config", None), "n_embd", None)
        if hidden is None:
            raise ValueError("model config has no hidden_size or n_embd")
        self.hidden_size = int(hidden)
        self._device = next(model.parameters()).device
        self._dtype = next(model.parameters()).dtype
        self.hook = SteeringHook().attach(model, self.layer)
        # Set by vitalis.gate.attach_writer. When present, generation writes
        # the life vector through the RMSNorm gate and leaves this hook at zero.
        self.writer = None
        self._torch = torch
        del probe

    def close(self) -> None:
        self.hook.close()
        if self.writer is not None:
            self.writer.close()
            self.writer = None

    def encode(self, text: str) -> np.ndarray:
        batch = self.encode_many([text])
        return batch[0]

    def encode_many(self, texts: list[str], batch_size: int = 8) -> np.ndarray:
        """Last-token states with steering forced off, so appraisal is the model's."""
        if not texts:
            return np.zeros((0, self.hidden_size), dtype=np.float64)
        saved = self.hook.delta
        self.hook.delta = None
        # Appraisal has to be the model's own state. Suspend the write gate
        # for the read, the same way the steering hook is cleared above.
        token = self.writer.push(None) if self.writer is not None else None
        chunks = []
        try:
            for start in range(0, len(texts), batch_size):
                chunks.append(self._encode_batch(texts[start : start + batch_size]))
        finally:
            self.hook.delta = saved
            if self.writer is not None:
                self.writer.pop(token)
        return np.concatenate(chunks, axis=0)

    def last_hidden(self, text: str, steer: np.ndarray | None) -> np.ndarray:
        """Last-token residual at the steered block. Tests use this."""
        self._set_delta(steer)
        try:
            return self._encode_batch([text])[0]
        finally:
            self._set_delta(None)

    def generate(
        self,
        messages: list[dict],
        steer: np.ndarray | None,
        max_new_tokens: int = 80,
    ) -> str:
        torch = self._torch
        prompt = self._format(messages)
        inputs = self._tokenize([prompt])
        token = None
        if self.writer is not None:
            # One write. The hook stays clear; the gate applies the life vector.
            token = self.writer.push(steer)
            self._set_delta(None)
        else:
            self._set_delta(steer)
        try:
            with torch.no_grad():
                output = self.model.generate(
                    **inputs,
                    max_new_tokens=int(max_new_tokens),
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=getattr(self.tokenizer, "eos_token_id", None),
                )
        finally:
            self._set_delta(None)
            if self.writer is not None:
                self.writer.pop(token)
        prompt_len = int(inputs["input_ids"].shape[1])
        new_tokens = output[0, prompt_len:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return text.strip()

    def spark_table(self, n: int = 512, seed: int = 0) -> tuple[np.ndarray, list[str]] | None:
        embedding = self.model.get_input_embeddings()
        if embedding is None:
            return None
        weight = embedding.weight.detach()
        if weight.shape[1] != self.hidden_size:
            return None
        vocab = int(weight.shape[0])
        rng = np.random.default_rng(seed)
        take = min(int(n), vocab)
        ids = rng.choice(vocab, size=take, replace=False)
        rows = weight[self._torch.as_tensor(ids, device=weight.device)].float().cpu().numpy()
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        rows = rows / np.maximum(norms, 1e-8)
        labels = []
        for index in ids:
            token = self.tokenizer.decode([int(index)])
            token = " ".join(token.split())
            labels.append(token[:18] or f"#{int(index)}")
        return rows.astype(np.float64), labels

    # ------------------------------------------------------------------
    def _format(self, messages: list[dict]) -> str:
        template = getattr(self.tokenizer, "chat_template", None)
        if template:
            return self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        lines = [f"{message['role']}: {message['content']}" for message in messages]
        lines.append("assistant:")
        return "\n".join(lines)

    def _tokenize(self, texts: list[str]) -> dict:
        encoded = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
        )
        return {key: value.to(self._device) for key, value in encoded.items()}

    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        inputs = self._tokenize(texts)
        captured: dict[str, Any] = {}

        def capture(module, args, output):
            del module, args
            hidden = output if isinstance(output, torch.Tensor) else output[0]
            captured["hidden"] = hidden.detach()

        # Registered after the steering hook, so a set delta is visible.
        handle = self.blocks[self.layer].register_forward_hook(capture)
        was = self.hook.delta
        try:
            with torch.no_grad():
                self.model(**inputs, use_cache=False)
        finally:
            handle.remove()
            self.hook.delta = was
        if "hidden" not in captured:
            raise RuntimeError("target block did not run during encode")
        hidden = captured["hidden"]
        mask = inputs["attention_mask"]
        index = mask.sum(dim=1) - 1
        rows = hidden[torch.arange(hidden.shape[0], device=hidden.device), index]
        return rows.float().cpu().numpy().astype(np.float64)

    def _set_delta(self, steer: np.ndarray | None) -> None:
        if steer is None:
            self.hook.delta = None
            return
        vector = np.asarray(steer, dtype=np.float64).reshape(-1)
        if vector.shape != (self.hidden_size,):
            raise ValueError(
                f"steer width {vector.shape[0]} != hidden size {self.hidden_size}"
            )
        self.hook.delta = self._torch.as_tensor(vector, dtype=self._dtype, device=self._device)


def load_transformers_host(
    model_id: str,
    *,
    device: str = "cpu",
    layer: int | None = None,
    layer_fraction: float = 0.62,
    dtype: str = "float32",
    trust_remote_code: bool = False,
) -> TransformersHost:
    """Load a causal LM and tokenizer. This is the slow step, not the overlay."""
    torch = _torch()
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "The transformers host needs the `transformers` package."
        ) from exc
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    torch_dtype = getattr(torch, dtype)
    # transformers 5 renamed torch_dtype to dtype. Older releases raise TypeError.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch_dtype, trust_remote_code=trust_remote_code,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, trust_remote_code=trust_remote_code,
        )
    model.to(torch.device(device))
    return TransformersHost(
        model,
        tokenizer,
        model_id=model_id,
        layer=layer,
        layer_fraction=layer_fraction,
    )
