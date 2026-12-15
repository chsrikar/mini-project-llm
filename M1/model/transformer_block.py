"""Pre-Norm Transformer block for M1."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from M1.configs.m1_config import M1Config
from M1.model.attention import GroupedQueryAttention
from M1.model.rmsnorm import RMSNorm
from M1.model.rope import RotaryPositionalEmbedding
from M1.model.swiglu import SwiGLU

if TYPE_CHECKING:
    from M1.inference.kv_cache import KVCache


class TransformerBlock(nn.Module):
    """Pre-Norm decoder block: x + Attn(RMSNorm(x)) -> x + SwiGLU(RMSNorm(x))."""

    def __init__(
        self,
        cfg: M1Config,
        layer_idx: int,
        rotary: RotaryPositionalEmbedding,
        use_sdpa: bool = True,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_dim, eps=cfg.rms_norm_eps)
        self.attn = GroupedQueryAttention(cfg, layer_idx=layer_idx, rotary=rotary, use_sdpa=use_sdpa)
        self.ffn_norm = RMSNorm(cfg.hidden_dim, eps=cfg.rms_norm_eps)
        self.mlp = SwiGLU(cfg.hidden_dim, cfg.intermediate_dim, bias=cfg.mlp_bias)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
        past_key_values: KVCache | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        attn_out, cache = self.attn(
            self.attn_norm(x),
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        x = x + attn_out
        x = x + self.mlp(self.ffn_norm(x))
        return x, cache
