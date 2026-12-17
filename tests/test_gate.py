"""Zero-init write gate, frozen reads, and one real training step."""

import numpy as np
import pytest

pytest.importorskip("torch")
import torch

from vitalis.gate import (
    GatedWriter,
    LifeWrite,
    ModelAdapter,
    calibrated_gate,
    fit_write_gate,
    run_gate_demo,
)


def test_calibrated_gate_is_the_residual_fraction_not_a_width_scale():
    assert calibrated_gate(32) == pytest.approx(0.18)
    assert calibrated_gate(1536) == pytest.approx(0.18)
    assert calibrated_gate(1536, 0.0) == 0.0


def test_reads_are_frozen_orthonormal_and_widths_differ_only_by_adapter():
    small = ModelAdapter.infer(32, 4, mid_layer=2, tap_dim=8)
    wide = ModelAdapter.infer(48, 6, mid_layer=3, tap_dim=8)
    assert (small.early_layer, small.mid_layer, small.write_layer) == (0, 2, 3)
    assert (wide.early_layer, wide.mid_layer, wide.write_layer) == (0, 3, 5)
    a = LifeWrite.build(small, seed=0)
    b = LifeWrite.build(wide, seed=0)
    for module, adapter in ((a, small), (b, wide)):
        early = module.early_R.detach().cpu().numpy()
        mid = module.mid_W.detach().cpu().numpy()
        assert early.shape == (adapter.hidden_size, adapter.tap_dim)
        assert mid.shape == early.shape
        assert not module.early_R.requires_grad
        assert not module.mid_W.requires_grad
        assert np.allclose(early.T @ early, np.eye(adapter.tap_dim), atol=1e-5)
        assert np.allclose(mid.T @ mid, np.eye(adapter.tap_dim), atol=1e-5)
        assert torch.count_nonzero(module.correct.weight) == 0
        assert float(module.gate.detach()) == 0.0


def test_zero_gate_leaves_the_hidden_state_and_the_formula_matches_when_open():
    adapter = ModelAdapter.infer(16, 3, mid_layer=1, tap_dim=4)
    module = LifeWrite.build(adapter, seed=1)
    hidden = torch.randn(2, 5, 16)
    life = torch.randn(16)
    early = torch.randn_like(hidden)
    mid = torch.randn_like(hidden)
    with torch.no_grad():
        shut = module(hidden, life, early, mid)
        module.gate.fill_(0.4)
        opened = module(hidden, life, early, mid)
    assert torch.allclose(shut, hidden, atol=1e-6)
    direction = life / life.norm().clamp_min(1e-6)
    direction = direction.view(1, 1, -1).expand_as(hidden)
    proposal_rms = direction.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    normed = direction / proposal_rms
    rms = hidden.pow(2).mean(-1, keepdim=True).add(1e-6).sqrt()
    expected = hidden + 0.4 * rms * normed
    assert torch.allclose(opened, expected, atol=1e-5)


def test_shut_gate_matches_base_logits_and_a_step_opens_it():
    pytest.importorskip("transformers")
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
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
    try:
        batch = {
            "input_ids": torch.tensor([[1, 4, 9, 12, 7]]),
            "attention_mask": torch.ones(1, 5, dtype=torch.long),
        }
        life = np.linspace(-0.3, 0.5, 32)

        def logits(vector):
            token = writer.push(vector)
            try:
                with torch.no_grad():
                    return model(**batch, use_cache=False).logits.detach().float()
            finally:
                writer.pop(token)

        base = logits(None)
        shut = logits(life)
        assert torch.equal(base, shut)
        target = torch.zeros(32)
        target[4] = 1.0
        trained = fit_write_gate(model, writer, batch, target, steps=6, lr=0.2)
        assert abs(trained["gate"]) > 1e-3
        assert trained["cosine_after"] > trained["cosine_before"] + 1e-3
        for parameter in model.parameters():
            assert parameter.requires_grad is False
    finally:
        writer.close()


def test_gate_demo_script_reports_a_shut_gate_and_a_moved_one():
    pytest.importorskip("transformers")
    text = run_gate_demo(seed=0)
    assert "gate shut" in text
    assert "0.000e+00" in text or "0.00e+00" in text
    assert "gradient steps" in text
