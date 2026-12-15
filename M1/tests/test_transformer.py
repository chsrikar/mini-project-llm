"""Unit tests for M1Transformer (forward, loss, causality, KV cache, gradients, 150M init)."""

from __future__ import annotations

import torch

from M1.configs.debug_config import get_debug_config
from M1.configs.m1_config import get_m1_config
from M1.model import M1Transformer


def test_transformer_forward_loss_and_padding_exclusion() -> None:
    torch.manual_seed(10)
    cfg = get_debug_config()
    model = M1Transformer(cfg)
    model.train()

    input_ids = torch.randint(4, cfg.vocab_size, (2, 16))
    labels = input_ids.clone()
    out = model(input_ids, labels=labels)
    assert out.logits.shape == (2, 16, cfg.vocab_size)
    assert out.loss is not None and torch.isfinite(out.loss)

    # Changing masked-out padding tokens must not change loss when attention_mask == 0 there
    input_a = input_ids.clone()
    input_b = input_ids.clone()
    mask = torch.ones_like(input_ids)
    mask[:, 10:] = 0
    input_a[:, 10:] = 0
    input_b[:, 10:] = 7
    labels_a = input_a.clone()
    labels_b = input_b.clone()

    out_a = model(input_a, attention_mask=mask, labels=labels_a)
    out_b = model(input_b, attention_mask=mask, labels=labels_b)
    assert out_a.loss is not None and out_b.loss is not None
    assert torch.allclose(out_a.loss, out_b.loss, atol=1e-6)


def test_transformer_causality_and_gradient_propagation() -> None:
    torch.manual_seed(11)
    cfg = get_debug_config()
    model = M1Transformer(cfg)
    model.train()

    x1 = torch.randint(0, cfg.vocab_size, (2, 16))
    x2 = x1.clone()
    x2[:, 8:] = (x2[:, 8:] + 5) % cfg.vocab_size

    model.eval()
    with torch.no_grad():
        l1 = model(x1).logits
        l2 = model(x2).logits
    assert torch.allclose(l1[:, :8, :], l2[:, :8, :], atol=1e-6)

    # Backward with gradient checkpointing enabled
    model.train()
    model.set_gradient_checkpointing(True)
    out = model(x1, labels=x1)
    assert out.loss is not None
    out.loss.backward()
    for p in model.unique_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_transformer_kv_cache_equivalence() -> None:
    torch.manual_seed(12)
    cfg = get_debug_config()
    model = M1Transformer(cfg)
    model.eval()

    tokens = torch.randint(0, cfg.vocab_size, (1, 15))
    with torch.no_grad():
        full = model(tokens).logits

        cache = model.create_kv_cache()
        prefill = model(tokens[:, :5], use_cache=True, past_key_values=cache)
        chunks = [prefill.logits]
        for t in range(5, 15):
            step = model(tokens[:, t : t + 1], use_cache=True, past_key_values=cache)
            chunks.append(step.logits)
        inc = torch.cat(chunks, dim=1)

    assert cache.seq_len == 15
    assert torch.allclose(full, inc, atol=1e-4)


def test_m1_150m_instantiation_and_init_diagnostics() -> None:
    torch.manual_seed(42)
    cfg = get_m1_config()
    model = M1Transformer(cfg)
    assert model.num_parameters() == 151_029_504

    diag = model.run_init_diagnostics(seq_len=32, batch_size=1)
    print(f"\n[M1 150M init diagnostics] {diag}")
    assert diag["all_finite"] == 1.0
    assert diag["max_layer_std"] < 5.0
    assert abs(diag["init_loss"] - diag["expected_random_loss"]) < 1.0
