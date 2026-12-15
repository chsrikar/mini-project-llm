"""SwiGLU Feed-Forward Network for M1."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    """Bias-free SwiGLU MLP: down(SiLU(gate(x)) * up(x))."""

    def __init__(self, hidden_dim: int, intermediate_dim: int, bias: bool = False) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=bias)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=bias)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"Expected last dimension {self.hidden_dim}, got {x.shape[-1]}."
            )
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
