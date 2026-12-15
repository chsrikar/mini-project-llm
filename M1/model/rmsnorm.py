"""Root Mean Square Layer Normalization (RMSNorm) for M1."""

from __future__ import annotations

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """RMSNorm(x) = (x / sqrt(mean(x^2) + eps)) * weight, computed in float32."""

    def __init__(self, hidden_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}.")
        self.hidden_dim = hidden_dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected last dimension {self.hidden_dim}, got {x.shape[-1]}."
            )
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        normed = x_fp32 * rms
        return (normed * self.weight.float()).to(x.dtype)
