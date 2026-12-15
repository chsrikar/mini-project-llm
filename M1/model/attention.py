"""Grouped Query Attention (GQA) for M1."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from M1.configs.m1_config import M1Config
from M1.model.rope import RotaryPositionalEmbedding, apply_rotary_pos_emb

if TYPE_CHECKING:
    from M1.inference.kv_cache import KVCache


def expand_kv_heads(x: torch.Tensor, num_key_value_groups: int) -> torch.Tensor:
    """Expand KV tensor from (B, num_kv_heads, T, D) to (B, num_heads, T, D)."""
    if num_key_value_groups == 1:
        return x
    bsz, n_kv, seq_len, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(bsz, n_kv, num_key_value_groups, seq_len, head_dim)
        .reshape(bsz, n_kv * num_key_value_groups, seq_len, head_dim)
    )


def build_causal_attention_mask(
    q_len: int,
    kv_len: int,
    past_len: int,
    attention_mask: torch.Tensor | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Build combined causal + padding boolean mask (B_or_1, 1, q_len, kv_len).

    Returns (safe_bool_mask, valid_query_rows_or_None) so fully masked rows
    cannot produce NaN in softmax.
    """
    q_pos = torch.arange(past_len, past_len + q_len, device=device).unsqueeze(1)
    k_pos = torch.arange(kv_len, device=device).unsqueeze(0)
    causal = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)  # (1, 1, q_len, kv_len)

    if attention_mask is None:
        return causal, None

    if attention_mask.ndim == 2:
        if attention_mask.shape[1] != kv_len:
            raise ValueError(
                f"attention_mask length ({attention_mask.shape[1]}) must match kv_len ({kv_len})."
            )
        key_valid = attention_mask[:, None, None, :].bool()
        combined = causal & key_valid
    elif attention_mask.ndim == 4:
        combined = causal & attention_mask.bool()
    else:
        raise ValueError(
            f"Unsupported attention_mask ndim={attention_mask.ndim}; expected 2 or 4."
        )

    has_valid_key = combined.any(dim=-1, keepdim=True)
    if bool(has_valid_key.all()):
        return combined, None

    safe_mask = combined.clone()
    safe_mask[..., 0] = safe_mask[..., 0] | (~has_valid_key.squeeze(-1))
    return safe_mask, has_valid_key


def manual_scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bool_mask: torch.Tensor | None = None,
    is_causal: bool = False,
) -> torch.Tensor:
    """Numerically stable fp32-softmax fallback attention."""
    head_dim = q.shape[-1]
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) / math.sqrt(float(head_dim))

    if bool_mask is not None:
        scores = scores.masked_fill(~bool_mask, float("-inf"))
    elif is_causal:
        q_len, kv_len = q.shape[-2], k.shape[-2]
        causal = torch.tril(torch.ones((q_len, kv_len), dtype=torch.bool, device=q.device))
        scores = scores.masked_fill(~causal, float("-inf"))

    probs = torch.softmax(scores, dim=-1).to(v.dtype)
    return torch.matmul(probs, v)


class GroupedQueryAttention(nn.Module):
    """Multi-head / Grouped-Query Attention with RoPE, SDPA, and manual fallback."""

    def __init__(
        self,
        cfg: M1Config,
        layer_idx: int,
        rotary: RotaryPositionalEmbedding,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        cfg.validate()
        self.layer_idx = layer_idx
        self.hidden_dim = cfg.hidden_dim
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_kv_heads
        self.num_kv_groups = cfg.num_key_value_groups
        self.head_dim = cfg.head_dim
        self.rotary = rotary
        self.use_sdpa = use_sdpa

        self.q_proj = nn.Linear(cfg.hidden_dim, self.num_heads * self.head_dim, bias=cfg.attention_bias)
        self.k_proj = nn.Linear(cfg.hidden_dim, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.v_proj = nn.Linear(cfg.hidden_dim, self.num_kv_heads * self.head_dim, bias=cfg.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, cfg.hidden_dim, bias=cfg.attention_bias)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        bsz, q_len, hidden = x.shape
        if hidden != self.hidden_dim:
            raise ValueError(f"Expected hidden_dim={self.hidden_dim}, got {hidden}.")

        q = self.q_proj(x).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        past_len = past_key_values.layer_seq_len(self.layer_idx) if past_key_values is not None else 0
        kv_len = past_len + q_len

        if position_ids is None:
            position_ids = torch.arange(
                past_len, past_len + q_len, device=x.device, dtype=torch.long
            ).unsqueeze(0)

        cos, sin = self.rotary(position_ids=position_ids)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_values is not None:
            k_all, v_all = past_key_values.update(self.layer_idx, k, v)
        else:
            k_all, v_all = k, v

        k_exp = expand_kv_heads(k_all, self.num_kv_groups)
        v_exp = expand_kv_heads(v_all, self.num_kv_groups)

        sdpa_available = self.use_sdpa and hasattr(F, "scaled_dot_product_attention")
        valid_query_rows: torch.Tensor | None = None

        if attention_mask is None and past_len == 0:
            if sdpa_available:
                attn_out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=True
                )
            else:
                attn_out = manual_scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True)
        elif attention_mask is None and q_len == 1:
            if sdpa_available:
                attn_out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, attn_mask=None, dropout_p=0.0, is_causal=False
                )
            else:
                attn_out = manual_scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False)
        else:
            bool_mask, valid_query_rows = build_causal_attention_mask(
                q_len=q_len,
                kv_len=kv_len,
                past_len=past_len,
                attention_mask=attention_mask,
                device=x.device,
            )
            if sdpa_available:
                attn_out = F.scaled_dot_product_attention(
                    q, k_exp, v_exp, attn_mask=bool_mask, dropout_p=0.0, is_causal=False
                )
            else:
                attn_out = manual_scaled_dot_product_attention(q, k_exp, v_exp, bool_mask=bool_mask)

        if valid_query_rows is not None:
            attn_out = attn_out * valid_query_rows.to(attn_out.dtype)

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        output = self.o_proj(attn_out)
        return output, (past_key_values if use_cache else None)
