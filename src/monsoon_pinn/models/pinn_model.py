"""Hybrid MONSOON-PINN architecture (Components A-E) and model factory for E1-E6."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

import torch
import torch.nn as nn

from monsoon_pinn.models.baseline_cnn import BaselineCNN
from monsoon_pinn.models.baseline_conv_lstm import BaselineConvLSTM
from monsoon_pinn.models.baseline_lstm import BaselineLSTM
from monsoon_pinn.models.prediction_head import RainfallPredictionHead
from monsoon_pinn.models.spatiotemporal_encoder import AtmosphericEncoder, TemporalEncoder
from monsoon_pinn.models.terrain_encoder import TerrainEncoder
from monsoon_pinn.models.uncertainty_head import ProbabilisticPredictionHead


class FeatureFusion(nn.Module):
    """Component D: Configurable fusion of atmospheric, temporal, terrain, and rainfall features."""

    def __init__(
        self,
        branch_channels: List[int],
        out_channels: int = 64,
        method: str = "gated",
        num_heads: int = 4,
    ) -> None:
        super().__init__()
        self.method = method.lower().strip()
        self.out_channels = out_channels
        self.num_branches = len(branch_channels)

        self.projections = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_c, out_channels, kernel_size=1),
                    nn.GroupNorm(min(8, out_channels), out_channels),
                    nn.GELU(),
                )
                for in_c in branch_channels
            ]
        )

        if self.method == "concat_conv":
            self.fuser = nn.Sequential(
                nn.Conv2d(out_channels * self.num_branches, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(min(8, out_channels), out_channels),
                nn.GELU(),
            )
        elif self.method == "gated":
            self.gate_net = nn.Sequential(
                nn.Conv2d(out_channels * self.num_branches, out_channels * self.num_branches, kernel_size=1),
                nn.Sigmoid(),
            )
            self.refine = nn.Sequential(
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
                nn.GroupNorm(min(8, out_channels), out_channels),
                nn.GELU(),
            )
        elif self.method == "cross_attention":
            heads = num_heads if out_channels % num_heads == 0 else 1
            self.attn = nn.MultiheadAttention(embed_dim=out_channels, num_heads=heads, batch_first=True)
            self.norm = nn.LayerNorm(out_channels)
        else:
            raise ValueError(
                f"Unsupported feature fusion method '{method}'. "
                "Choose 'concat_conv', 'gated', or 'cross_attention'."
            )

    def forward(self, branches: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        if len(branches) != self.num_branches:
            raise ValueError(f"Expected {self.num_branches} branches, got {len(branches)}.")

        projected = [proj(b) for proj, b in zip(self.projections, branches)]

        if self.method == "concat_conv":
            fused = self.fuser(torch.cat(projected, dim=1))
            return {"fused": fused}

        if self.method == "gated":
            concat = torch.cat(projected, dim=1)
            gates = self.gate_net(concat)
            gate_chunks = torch.chunk(gates, self.num_branches, dim=1)
            weighted_sum = sum(g * p for g, p in zip(gate_chunks, projected))
            fused = self.refine(weighted_sum)
            # Average spatial gate magnitude per branch for interpretability
            gate_weights = torch.stack([g.mean(dim=(1, 2, 3)) for g in gate_chunks], dim=1)
            return {"fused": fused, "fusion_gates": gate_weights}

        # cross_attention: query = first branch (temporal/atmospheric), key/value = stacked branch tokens per pixel
        b, c, h, w = projected[0].shape
        stacked = torch.stack(projected, dim=1)  # [B, N_branches, C, H, W]
        tokens = stacked.permute(0, 3, 4, 1, 2).reshape(b * h * w, self.num_branches, c)
        query = tokens[:, :1, :]  # [B*H*W, 1, C]
        attn_out, attn_weights = self.attn(query, tokens, tokens)
        out = self.norm(query + attn_out).squeeze(1)  # [B*H*W, C]
        fused = out.reshape(b, h, w, c).permute(0, 3, 1, 2)
        return {"fused": fused, "fusion_gates": attn_weights.squeeze(1).reshape(b, h, w, self.num_branches).mean(dim=(1, 2))}


class MonsoonPINN(nn.Module):
    """Modular hybrid Physics-Informed Spatiotemporal Neural Network for Kerala monsoon rainfall."""

    def __init__(self, model_config: Mapping[str, Any]) -> None:
        super().__init__()
        arch = model_config.get("architecture", {})
        atm_cfg = model_config.get("atmospheric_encoder", {})
        tmp_cfg = model_config.get("temporal_encoder", {})
        ter_cfg = model_config.get("terrain_encoder", {})
        fus_cfg = model_config.get("feature_fusion", {})
        head_cfg = model_config.get("prediction_head", {})

        c_atm = int(arch.get("in_atmosphere_channels", 6))
        c_ter = int(arch.get("in_terrain_channels", 3))
        c_rf = int(arch.get("in_rainfall_channels", 1))
        include_coords = bool(arch.get("include_coordinates", True))
        t_out = int(arch.get("forecast_horizon", 3))

        # Component A: Atmospheric encoder
        self.atmospheric_encoder = AtmosphericEncoder(
            in_channels=c_atm,
            hidden_channels=atm_cfg.get("hidden_channels", [32, 64, 64]),
            kernel_size=int(atm_cfg.get("kernel_size", 3)),
            norm=str(atm_cfg.get("norm", "group")),
            num_groups=int(atm_cfg.get("num_groups", 8)),
            activation=str(atm_cfg.get("activation", "gelu")),
            dropout=float(atm_cfg.get("dropout", 0.1)),
            use_residual=bool(atm_cfg.get("use_residual", True)),
        )

        # Lightweight rainfall history encoder (spatial + temporal summary)
        rf_hidden = 32
        self.rainfall_encoder = nn.Sequential(
            nn.Conv2d(c_rf, rf_hidden, kernel_size=3, padding=1),
            nn.GroupNorm(min(4, rf_hidden), rf_hidden),
            nn.GELU(),
        )

        # Component B: Temporal encoder over atmospheric + rainfall features
        tmp_in_c = self.atmospheric_encoder.out_channels + rf_hidden
        self.temporal_encoder = TemporalEncoder(
            in_channels=tmp_in_c,
            hidden_channels=int(tmp_cfg.get("hidden_channels", 64)),
            encoder_type=str(tmp_cfg.get("type", "conv_lstm")),
            num_layers=int(tmp_cfg.get("num_layers", 2)),
            kernel_size=int(tmp_cfg.get("kernel_size", 3)),
            dropout=float(tmp_cfg.get("dropout", 0.1)),
        )

        # Component C: Optional Terrain encoder
        self.use_terrain = bool(ter_cfg.get("enabled", True))
        branch_channels = [
            self.atmospheric_encoder.out_channels,  # Latest atmospheric state
            self.temporal_encoder.out_channels,     # Temporal evolution
            rf_hidden,                              # Latest rainfall state
        ]
        if self.use_terrain:
            self.terrain_encoder: Optional[TerrainEncoder] = TerrainEncoder(
                in_terrain_channels=c_ter,
                include_coordinates=include_coords,
                hidden_channels=ter_cfg.get("hidden_channels", [16, 32, 64]),
                kernel_size=int(ter_cfg.get("kernel_size", 3)),
                norm=str(ter_cfg.get("norm", "group")),
                num_groups=int(ter_cfg.get("num_groups", 4)),
                activation=str(ter_cfg.get("activation", "gelu")),
            )
            branch_channels.append(self.terrain_encoder.out_channels)
        else:
            self.terrain_encoder = None

        # Component D: Feature fusion
        fusion_hidden = int(fus_cfg.get("hidden_channels", 64))
        self.feature_fusion = FeatureFusion(
            branch_channels=branch_channels,
            out_channels=fusion_hidden,
            method=str(fus_cfg.get("method", "gated")),
            num_heads=int(fus_cfg.get("num_heads", 4)),
        )

        # Component E: Prediction head (deterministic or probabilistic)
        self.probabilistic = bool(head_cfg.get("probabilistic", False))
        if self.probabilistic:
            self.prediction_head: nn.Module = ProbabilisticPredictionHead(
                in_channels=fusion_hidden,
                forecast_horizon=t_out,
                hidden_channels=int(head_cfg.get("hidden_channels", 64)),
                distribution=str(head_cfg.get("distribution", "gaussian")),
                quantiles=head_cfg.get("quantiles", [0.1, 0.5, 0.9]),
                softplus_beta=float(head_cfg.get("softplus_beta", 1.0)),
            )
        else:
            self.prediction_head = RainfallPredictionHead(
                in_channels=fusion_hidden,
                forecast_horizon=t_out,
                hidden_channels=int(head_cfg.get("hidden_channels", 64)),
                softplus_beta=float(head_cfg.get("softplus_beta", 1.0)),
            )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Run end-to-end forward pass given a MONSOON-PINN tensor contract batch."""
        atm = batch["atmosphere"]            # [B, T, C_atm, H, W]
        rf = batch["rainfall_history"]       # [B, T, 1, H, W]
        terrain = batch["terrain"]           # [B, C_terrain, H, W]
        coords = batch.get("coordinates")    # [B, 2, H, W]

        b, t, _, h, w = atm.shape
        atm_seq_feat = self.atmospheric_encoder(atm)  # [B, T, C_a, H, W]
        rf_seq_feat = self.rainfall_encoder(rf.reshape(b * t, rf.shape[2], h, w)).reshape(b, t, -1, h, w)

        st_input = torch.cat([atm_seq_feat, rf_seq_feat], dim=2)
        temporal_feat = self.temporal_encoder(st_input)  # [B, C_tmp, H, W]

        branches = [atm_seq_feat[:, -1], temporal_feat, rf_seq_feat[:, -1]]
        if self.use_terrain and self.terrain_encoder is not None:
            terrain_feat = self.terrain_encoder(terrain, coords)
            branches.append(terrain_feat)

        fusion_out = self.feature_fusion(branches)
        fused = fusion_out["fused"]
        head_out = self.prediction_head(fused)

        outputs: Dict[str, torch.Tensor] = (
            dict(head_out) if isinstance(head_out, dict) else {"prediction": head_out}
        )
        outputs["fused_features"] = fused
        if "fusion_gates" in fusion_out:
            outputs["fusion_gates"] = fusion_out["fusion_gates"]
        return outputs


def build_model(model_config: Mapping[str, Any], input_steps: int = 7) -> nn.Module:
    """Instantiate a MONSOON-PINN or baseline model from configuration."""
    arch = model_config.get("architecture", {})
    model_type = str(arch.get("model_type", "monsoon_pinn")).lower().strip()
    c_atm = int(arch.get("in_atmosphere_channels", 6))
    c_rf = int(arch.get("in_rainfall_channels", 1))
    t_out = int(arch.get("forecast_horizon", 3))
    head_cfg = model_config.get("prediction_head", {})
    softplus_beta = float(head_cfg.get("softplus_beta", 1.0))

    if model_type == "baseline_cnn":
        return BaselineCNN(
            in_atmosphere_channels=c_atm,
            in_rainfall_channels=c_rf,
            input_steps=input_steps,
            forecast_horizon=t_out,
            hidden_channels=int(head_cfg.get("hidden_channels", 64)),
            softplus_beta=softplus_beta,
        )
    if model_type == "baseline_lstm":
        return BaselineLSTM(
            in_atmosphere_channels=c_atm,
            in_rainfall_channels=c_rf,
            forecast_horizon=t_out,
            hidden_size=int(model_config.get("temporal_encoder", {}).get("hidden_channels", 64)),
            num_layers=int(model_config.get("temporal_encoder", {}).get("num_layers", 2)),
            softplus_beta=softplus_beta,
        )
    if model_type == "baseline_conv_lstm":
        tmp_cfg = model_config.get("temporal_encoder", {})
        return BaselineConvLSTM(
            in_atmosphere_channels=c_atm,
            in_rainfall_channels=c_rf,
            forecast_horizon=t_out,
            hidden_channels=int(tmp_cfg.get("hidden_channels", 64)),
            num_layers=int(tmp_cfg.get("num_layers", 2)),
            kernel_size=int(tmp_cfg.get("kernel_size", 3)),
            dropout=float(tmp_cfg.get("dropout", 0.1)),
            softplus_beta=softplus_beta,
        )
    if model_type == "monsoon_pinn":
        return MonsoonPINN(model_config)

    raise ValueError(
        f"Unknown model_type '{model_type}'. "
        "Supported: 'baseline_cnn', 'baseline_lstm', 'baseline_conv_lstm', 'monsoon_pinn'."
    )
