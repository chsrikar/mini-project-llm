"""Grid-point LSTM baseline model for spatiotemporal rainfall forecasting."""

from __future__ import annotations

from typing import Dict, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F


class BaselineLSTM(nn.Module):
    """Per-grid-point temporal LSTM baseline (no spatial convolutions)."""

    def __init__(
        self,
        in_atmosphere_channels: int = 6,
        in_rainfall_channels: int = 1,
        forecast_horizon: int = 3,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.1,
        softplus_beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.softplus_beta = softplus_beta
        in_features = in_atmosphere_channels + in_rainfall_channels

        self.lstm = nn.LSTM(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Linear(hidden_size, forecast_horizon)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        atm = batch["atmosphere"]  # [B, T, C_atm, H, W]
        rf = batch["rainfall_history"]  # [B, T, 1, H, W]
        x = torch.cat([atm, rf], dim=2)  # [B, T, C, H, W]
        b, t, c, h, w = x.shape

        # Reshape to [B * H * W, T, C]
        seq = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, t, c)
        out, _ = self.lstm(seq)
        last_hidden = out[:, -1, :]  # [B * H * W, hidden_size]
        raw = self.head(last_hidden)  # [B * H * W, T_out]
        pred = F.softplus(raw, beta=self.softplus_beta)
        pred = pred.reshape(b, h, w, self.forecast_horizon).permute(0, 3, 1, 2).unsqueeze(2)
        return {"prediction": pred}
