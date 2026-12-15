"""Component E: Deterministic nonnegative rainfall prediction head."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RainfallPredictionHead(nn.Module):
    """Maps fused latent representation [B, C, H, W] to nonnegative rainfall [B, T_out, 1, H, W]."""

    def __init__(
        self,
        in_channels: int,
        forecast_horizon: int = 3,
        hidden_channels: int = 64,
        softplus_beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.softplus_beta = softplus_beta
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, hidden_channels), hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, forecast_horizon, kernel_size=1),
        )

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        raw = self.net(fused_features)  # [B, T_out, H, W]
        nonneg = F.softplus(raw, beta=self.softplus_beta)
        return nonneg.unsqueeze(2)  # [B, T_out, 1, H, W]
