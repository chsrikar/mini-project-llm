"""Unit tests for M1 GroupedQueryAttention (GQA)."""

from __future__ import annotations

import math

import torch

from M1.configs.debug_config import get_debug_config
from M1.inference.kv_cache import KVCache
from M1.model.attention import GroupedQueryAttention
from M1.model.rope import RotaryPositionalEmbedding, apply_rotary_pos_emb


def test_gqa_head_mapping_and_slow_reference() -> None:
    torch.manual_seed(0)
    cfg = get_debug_config(hidden_dim=192, num_attention_heads=6, num_kv_heads=2, head_dim=32)
    rotary = RotaryPositionalEmbedding(head_dim=cfg.head_dim, max_seq_len=64, theta=cfg.rope_theta)
    attn = GroupedQueryAttention(cfg, layer_idx=0, rotary=rotary, use_sdpa=True)

    x = torch.randn(2, 10, 192)
    with torch.no_grad():
        out_sdpa, _ = attn(x)
        assert out_sdpa.shape == (2, 10, 192)

        # Manual per-head slow loop reference
        q = attn.q_proj(x).view(2, 10, 6, 32).transpose(1, 2)
        k = attn.k_proj(x).view(2, 10, 2, 32).transpose(1, 2)
        v = attn.v_proj(x).view(2, 10, 2, 32).transpose(1, 2)
        cos, sin = rotary(seq_len=10)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        causal = torch.tril(torch.ones(10, 10, dtype=torch.bool))
        head_outs = []
        for h in range(6):
            kvh = h // 3
            scores = (q[:, h] @ k[:, kvh].transpose(-2, -1)) / math.sqrt(32.0)
            scores = scores.masked_fill(~causal, float("-inf"))
            head_outs.append(torch.softmax(scores, dim=-1) @ v[:, kvh])
        ref = attn.o_proj(torch.stack(head_outs, dim=1).transpose(1, 2).contiguous().view(2, 10, 192))

    assert torch.allclose(out_sdpa, ref, atol=1e-5)


def test_sdpa_and_manual_fallback_with_padding_mask() -> None:
    torch.manual_seed(4)
    cfg = get_debug_config()
    rotary = RotaryPositionalEmbedding(head_dim=cfg.head_dim, max_seq_len=64, theta=cfg.rope_theta)
    attn_sdpa = GroupedQueryAttention(cfg, layer_idx=0, rotary=rotary, use_sdpa=True)
    attn_manual = GroupedQueryAttention(cfg, layer_idx=0, rotary=rotary, use_sdpa=False)
    attn_manual.load_state_dict(attn_sdpa.state_dict())

    x = torch.randn(2, 8, cfg.hidden_dim)
    # Include both right-padding and an all-masked leading position to test NaN safety
    mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 0, 0, 0],
            [0, 0, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    with torch.no_grad():
        out_sdpa, _ = attn_sdpa(x, attention_mask=mask)
        out_manual, _ = attn_manual(x, attention_mask=mask)

    assert torch.isfinite(out_sdpa).all()
    assert torch.isfinite(out_manual).all()
    assert torch.allclose(out_sdpa, out_manual, atol=1e-5)


def test_gqa_kv_cache_stores_only_kv_heads() -> None:
    cfg = get_debug_config(hidden_dim=128, num_attention_heads=4, num_kv_heads=2, head_dim=32)
    rotary = RotaryPositionalEmbedding(head_dim=32, max_seq_len=64)
    attn = GroupedQueryAttention(cfg, layer_idx=0, rotary=rotary)
    cache = KVCache(num_layers=1)

    x = torch.randn(1, 5, 128)
    out, ret_cache = attn(x, past_key_values=cache, use_cache=True)
    assert out.shape == (1, 5, 128)
    assert ret_cache is cache
    assert cache.keys[0] is not None
    assert cache.keys[0].shape == (1, 2, 5, 32)
    cache.reset()
    assert cache.seq_len == 0
