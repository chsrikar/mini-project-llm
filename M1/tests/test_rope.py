"""Unit tests for M1 RotaryPositionalEmbedding (standard RoPE)."""

from __future__ import annotations

import torch

from M1.model.rope import RotaryPositionalEmbedding, apply_rotary_pos_emb


def test_rope_dimensions_and_variable_length() -> None:
    rope = RotaryPositionalEmbedding(head_dim=64, max_seq_len=32, theta=10000.0)
    cos, sin = rope(seq_len=16)
    assert cos.shape == (1, 16, 64)
    assert sin.shape == (1, 16, 64)

    # Variable length exceeding initial max_seq_len auto-extends cache cleanly
    cos_long, sin_long = rope(seq_len=64)
    assert cos_long.shape == (1, 64, 64)
    assert sin_long.shape == (1, 64, 64)
    assert torch.equal(cos_long[:, :16, :], cos)

    q = torch.randn(2, 12, 64, 64)
    k = torch.randn(2, 4, 64, 64)
    q_rot, k_rot = apply_rotary_pos_emb(q, k, cos_long, sin_long)
    assert q_rot.shape == q.shape
    assert k_rot.shape == k.shape


def test_rope_position_consistency_and_norm_preservation() -> None:
    torch.manual_seed(42)
    rope = RotaryPositionalEmbedding(head_dim=64, max_seq_len=512, theta=10000.0)

    q = torch.randn(1, 4, 1, 64)
    k = torch.randn(1, 4, 1, 64)
    pos_q = torch.tensor([[19]])
    pos_k = torch.tensor([[7]])

    cos_q, sin_q = rope(position_ids=pos_q)
    cos_k, sin_k = rope(position_ids=pos_k)
    q_r1, _ = apply_rotary_pos_emb(q, k, cos_q, sin_q)
    _, k_r1 = apply_rotary_pos_emb(q, k, cos_k, sin_k)
    score_1 = (q_r1 * k_r1).sum(dim=-1)

    shift = 137
    cos_qs, sin_qs = rope(position_ids=pos_q + shift)
    cos_ks, sin_ks = rope(position_ids=pos_k + shift)
    q_r2, _ = apply_rotary_pos_emb(q, k, cos_qs, sin_qs)
    _, k_r2 = apply_rotary_pos_emb(q, k, cos_ks, sin_ks)
    score_2 = (q_r2 * k_r2).sum(dim=-1)

    assert torch.allclose(score_1, score_2, atol=1e-5)
    assert torch.allclose(q_r1.norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    assert torch.allclose(k_r1.norm(dim=-1), k.norm(dim=-1), atol=1e-5)
