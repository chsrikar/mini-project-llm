"""Data-driven 2D CNN baseline model (Experiment E1)."""

from __future__ import annotations

from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineCNN(nn.Module):
    """Purely data-driven spatial 2D CNN baseline over stacked historical time steps.

    Ignores terrain and physics constraints so it serves as Experiment E1 baseline.
    """

    def __init__(
        self,
        in_atmosphere_channels: int = 6,
        in_rainfall_channels: int = 1,
        input_steps: int = 7,
        forecast_horizon: int = 3,
        hidden_channels: int = 64,
        softplus_beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_steps = input_steps
        self.forecast_horizon = forecast_horizon
        self.softplus_beta = softplus_beta

        in_channels = input_steps * (in_atmosphere_channels + in_rainfall_channels)
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, hidden_channels), num_channels=hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(num_groups=min(8, hidden_channels), num_channels=hidden_channels),
            nn.GELU(),
            nn.Conv2d(hidden_channels, forecast_horizon, kernel_size=1),
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Forward pass accepting standard MONSOON-PINN batch contract."""
        atm = batch["atmosphere"]  # [B, T, C_atm, H, W]
        rf = batch["rainfall_history"]  # [B, T, 1, H, W]
        if atm.shape[1] != self.input_steps:
            raise ValueError(f"BaselineCNN expected T={self.input_steps}, got T={atm.shape[1]}.")

        x = torch.cat([atm, rf], dim=2)  # [B, T, C_atm + 1, H, W]
        b, t, c, h, w = x.shape
        x_flat = x.reshape(b, t * c, h, w)
        raw_out = self.net(x_flat)  # [B, T_out, H, W]
        pred = F.softplus(raw_out, beta=self.softplus_beta).unsqueeze(2)  # [B, T_out, 1, H, W]
        return {"prediction": pred}
