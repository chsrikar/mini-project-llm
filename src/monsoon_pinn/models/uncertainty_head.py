"""Component E (Probabilistic): Uncertainty-aware rainfall prediction head."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class ProbabilisticPredictionHead(nn.Module):
    """Probabilistic rainfall head supporting Gaussian, Gamma, or Quantile outputs.

    Ensures all rainfall predictions and quantiles remain strictly nonnegative.
    """

    def __init__(
        self,
        in_channels: int,
        forecast_horizon: int = 3,
        hidden_channels: int = 64,
        distribution: str = "gaussian",
        quantiles: Sequence[float] = (0.1, 0.5, 0.9),
        softplus_beta: float = 1.0,
        eps: float = 1e-5,
    ) -> None:
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.distribution = distribution.lower().strip()
        self.quantiles = tuple(float(q) for q in quantiles)
        self.softplus_beta = softplus_beta
        self.eps = eps

        self.backbone = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GroupNorm(min(8, hidden_channels), hidden_channels),
            nn.GELU(),
        )

        if self.distribution in ("gaussian", "gamma"):
            out_channels = 2 * forecast_horizon
        elif self.distribution == "quantiles":
            out_channels = len(self.quantiles) * forecast_horizon
        else:
            raise ValueError(
                f"Unsupported probabilistic distribution '{distribution}'. "
                "Choose 'gaussian', 'gamma', or 'quantiles'."
            )
        self.proj = nn.Conv2d(hidden_channels, out_channels, kernel_size=1)

    def forward(self, fused_features: torch.Tensor) -> Dict[str, torch.Tensor]:
        b, _, h, w = fused_features.shape
        feat = self.backbone(fused_features)
        raw = self.proj(feat)

        if self.distribution == "gaussian":
            raw_mu, raw_sigma = torch.chunk(raw, 2, dim=1)
            mu = F.softplus(raw_mu, beta=self.softplus_beta).unsqueeze(2)
            sigma = (F.softplus(raw_sigma, beta=self.softplus_beta) + self.eps).unsqueeze(2)
            return {"prediction": mu, "std": sigma}

        if self.distribution == "gamma":
            raw_alpha, raw_beta = torch.chunk(raw, 2, dim=1)
            alpha = (F.softplus(raw_alpha, beta=self.softplus_beta) + self.eps).unsqueeze(2)
            beta = (F.softplus(raw_beta, beta=self.softplus_beta) + self.eps).unsqueeze(2)
            mean = alpha / beta
            std = torch.sqrt(alpha) / beta
            return {"prediction": mean, "std": std, "gamma_alpha": alpha, "gamma_beta": beta}

        # Quantiles: enforce nonnegative & non-crossing quantiles via cumulative Softplus increments
        num_q = len(self.quantiles)
        q_raw = raw.reshape(b, self.forecast_horizon, num_q, h, w)
        q_increments = F.softplus(q_raw, beta=self.softplus_beta)
        quantiles_out = torch.cumsum(q_increments, dim=2)  # [B, T_out, Q, H, W]
        median_idx = num_q // 2
        point_est = quantiles_out[:, :, median_idx : median_idx + 1, :, :]
        return {"prediction": point_est, "quantiles": quantiles_out}
