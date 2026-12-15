"""Rotary Positional Embeddings (RoPE) for M1 (standard RoPE without YaRN)."""

from __future__ import annotations

import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (i, i + head_dim // 2) for rotary positional embedding."""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate query and key tensors of shape (B, H, T, D) using cos/sin of shape (B, T, D) or (1, T, D)."""
    if q.shape[-1] != cos.shape[-1] or k.shape[-1] != cos.shape[-1]:
        raise ValueError(
            f"Head dimension mismatch: q={q.shape[-1]}, k={k.shape[-1]}, cos={cos.shape[-1]}."
        )
    cos_b = cos.unsqueeze(1)
    sin_b = sin.unsqueeze(1)
    q_rot = (q.float() * cos_b) + (rotate_half(q.float()) * sin_b)
    k_rot = (k.float() * cos_b) + (rotate_half(k.float()) * sin_b)
    return q_rot.to(q.dtype), k_rot.to(k.dtype)


class RotaryPositionalEmbedding(nn.Module):
    """Standard Rotary Positional Embedding with cached float32 cosine and sine tables."""

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
    ) -> None:
        super().__init__()
        if head_dim <= 0 or head_dim % 2 != 0:
            raise ValueError(f"head_dim must be positive and even, got {head_dim}.")
        self.head_dim = head_dim
        self.theta = float(theta)

        d = torch.arange(0, head_dim, 2, dtype=torch.float64)
        inv_freq = (1.0 / (self.theta ** (d / float(head_dim)))).float()
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("_cos_cached", torch.empty(0, head_dim, dtype=torch.float32), persistent=False)
        self.register_buffer("_sin_cached", torch.empty(0, head_dim, dtype=torch.float32), persistent=False)
        self._cached_len = 0

        if max_seq_len > 0:
            self._build_cache(max_seq_len, device=inv_freq.device)

    def _build_cache(self, seq_len: int, device: torch.device) -> None:
        positions = torch.arange(seq_len, dtype=torch.float64, device=device)
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float64)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self._cos_cached = emb.cos().float()
        self._sin_cached = emb.sin().float()
        self._cached_len = seq_len

    def forward(
        self,
        seq_len: int | None = None,
        position_ids: torch.Tensor | None = None,
        device: torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached (cos, sin) of shape (B, T, head_dim) or (1, T, head_dim)."""
        if position_ids is not None:
            target_device = position_ids.device
            needed = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 0
            if needed > self._cached_len or self._cos_cached.device != target_device:
                self._build_cache(max(needed, self._cached_len), device=target_device)
            cos = self._cos_cached[position_ids]
            sin = self._sin_cached[position_ids]
            if cos.ndim == 2:
                cos = cos.unsqueeze(0)
                sin = sin.unsqueeze(0)
            return cos, sin

        if seq_len is None:
            raise ValueError("Either seq_len or position_ids must be provided.")
        target_device = device or self._cos_cached.device
        if seq_len > self._cached_len or self._cos_cached.device != target_device:
            self._build_cache(max(seq_len, self._cached_len), device=target_device)
        cos = self._cos_cached[:seq_len].unsqueeze(0)
        sin = self._sin_cached[:seq_len].unsqueeze(0)
        return cos, sin
