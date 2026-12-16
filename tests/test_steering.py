"""Steering hook and a tiny real GPT-2 stack. No checkpoint download."""

import numpy as np
import pytest

pytest.importorskip("torch")
import torch
import torch.nn as nn

from vitalis.steering import SteeringHook, find_transformer_blocks


class Block(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.self_attn = nn.Identity()
        self.lin = nn.Linear(width, width)

    def forward(self, hidden):
        return self.lin(hidden)


class Llamaish(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([Block(6) for _ in range(3)])


class Gptish(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.transformer = nn.Module()
        self.transformer.h = nn.ModuleList([Block(6) for _ in range(2)])


def test_known_layouts_resolve_to_their_block_lists():
    assert len(find_transformer_blocks(Llamaish())) == 3
    assert len(find_transformer_blocks(Gptish())) == 2


def test_hook_adds_the_delta_and_can_be_removed():
    model = Llamaish()
    layer = model.model.layers[1]
    hook = SteeringHook().attach(model, 1)
    data = torch.randn(2, 4, 6)
    delta = torch.linspace(-0.3, 0.3, 6)
    with torch.no_grad():
        raw = layer.lin(data)
        hook.delta = delta
        steered = layer(data)
        hook.delta = None
        plain = layer(data)
    assert torch.allclose(steered, raw + delta.view(1, 1, -1), atol=1e-6)
    assert torch.allclose(plain, raw, atol=1e-6)
    hook.close()
    with torch.no_grad():
        hook.delta = delta
        after_close = layer(data)
    assert torch.allclose(after_close, raw, atol=1e-6)


def test_tuple_output_keeps_the_rest_of_the_tuple():
    class TupleBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.attn = nn.Identity()

        def forward(self, hidden):
            return (hidden, {"present": hidden.shape})

    class Optish(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.decoder = nn.Module()
            self.model.decoder.layers = nn.ModuleList([TupleBlock(), TupleBlock()])

    model = Optish()
    hook = SteeringHook().attach(model, 0)
    hook.delta = torch.ones(4)
    hidden, extra = model.model.decoder.layers[0](torch.zeros(1, 2, 4))
    assert torch.allclose(hidden, torch.ones(1, 2, 4))
    assert extra == {"present": torch.Size([1, 2, 4])}
    hook.close()


def test_transformers_host_steers_a_random_gpt2_block():
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    from vitalis.hosts.transformers_host import TransformersHost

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
    model = GPT2LMHeadModel(config)
    model.eval()
    host = TransformersHost(model, _TinyTokenizer(), model_id="tiny-gpt2", layer=2)
    try:
        base = host.last_hidden("hello there", None)
        delta = np.linspace(-0.25, 0.25, 32)
        steered = host.last_hidden("hello there", delta)
        assert np.allclose(steered - base, delta, atol=1e-4)
        again = host.encode("hello there")
        assert np.allclose(again, base, atol=1e-4)
        text = host.generate([{"role": "user", "content": "hi"}], delta, max_new_tokens=2)
        assert isinstance(text, str)
    finally:
        host.close()


class _TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1
    pad_token = "<pad>"
    eos_token = "<eos>"
    chat_template = None

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=32):
        del return_tensors, padding, truncation
        if isinstance(texts, str):
            texts = [texts]
        rows = []
        for text in texts:
            ids = [1] + [(byte % 60) + 2 for byte in text.encode("utf-8")][: max_length - 1]
            rows.append(ids or [1])
        width = max(len(row) for row in rows)
        input_ids = []
        mask = []
        for row in rows:
            pad = width - len(row)
            input_ids.append(row + [0] * pad)
            mask.append([1] * len(row) + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(mask),
        }

    def decode(self, ids, skip_special_tokens=True):
        del skip_special_tokens
        return "token"


def test_extract_cache_roundtrip(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    from vitalis.basis import EmotionBasis
    from vitalis.extract import cache_path, extract_basis, load_or_extract
    from vitalis.hosts.transformers_host import TransformersHost

    monkeypatch.setenv("VITALIS_CACHE", str(tmp_path))
    config = GPT2Config(
        vocab_size=80,
        n_positions=128,
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_inner=64,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )
    model = GPT2LMHeadModel(config).eval()
    host = TransformersHost(
        model, _TinyTokenizer(), model_id="tiny-extract", layer=1, max_length=96
    )
    try:
        basis, path = load_or_extract(host, host.layer, progress=False)
        assert path == cache_path(host.model_id, host.layer)
        assert basis.directions.shape == (9, 32)
        assert np.allclose(np.linalg.norm(basis.directions, axis=1), 1.0, atol=1e-5)
        calls = {"n": 0}
        real = host.encode_many

        def counting(texts, batch_size=8):
            calls["n"] += 1
            return real(texts, batch_size=batch_size)

        host.encode_many = counting
        loaded, _ = load_or_extract(host, host.layer, progress=False)
        assert calls["n"] == 0
        assert isinstance(loaded, EmotionBasis)
        assert np.allclose(loaded.directions, basis.directions)
    finally:
        host.close()
