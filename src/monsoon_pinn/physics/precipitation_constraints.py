"""Physics Module E: Precipitation physical constraints and spatial/temporal diagnostics."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from monsoon_pinn.physics.moisture_transport import (
    EARTH_RADIUS_M,
    PhysicsTermOutput,
    compute_grid_spacing_tensors,
    masked_mean,
    spatial_gradient_2d,
)


class PrecipitationConstraintsPhysics(nn.Module):
    """Evaluates precipitation nonnegativity, spatial smoothness, temporal consistency, and bounds.

    Note: Precipitation is NOT a conserved quantity on its own; no standalone precipitation
    conservation law is imposed.
    """

    def __init__(self, physics_config: Mapping[str, Any]) -> None:
        super().__init__()
        constants = physics_config.get("constants", {})
        geom = physics_config.get("geometry", {})
        scales = physics_config.get("characteristic_scales", {})
        mod_cfg = physics_config.get("modules", {}).get("precipitation_constraints", {})

        self.earth_radius = float(constants.get("earth_radius", EARTH_RADIUS_M))
        self.coordinate_mode = str(geom.get("coordinate_mode", "spherical"))
        self.boundary_mode = str(geom.get("boundary_mode", "replicate"))
        self.rain_scale = float(scales.get("rainfall_rate", 1.0e-4))
        self.enforce_nonnegative = bool(mod_cfg.get("enforce_nonnegative", True))
        self.spatial_smoothness_weight = float(mod_cfg.get("spatial_smoothness_weight", 0.01))
        self.temporal_consistency_weight = float(mod_cfg.get("temporal_consistency_weight", 0.01))
        self.extreme_threshold_mm_day = float(mod_cfg.get("extreme_threshold_mm_day", 64.5))
        self.extreme_weight_multiplier = float(mod_cfg.get("extreme_weight_multiplier", 2.0))

    def compute_extreme_event_weights(self, target_kg_m2_s: torch.Tensor) -> torch.Tensor:
        """Compute per-pixel weights amplifying heavy/extreme rainfall events (>= threshold mm/day)."""
        threshold_si = self.extreme_threshold_mm_day / 86400.0
        weights = torch.ones_like(target_kg_m2_s)
        extreme_mask = target_kg_m2_s >= threshold_si
        return torch.where(extreme_mask, torch.full_like(weights, self.extreme_weight_multiplier), weights)

    def forward(
        self,
        prediction: torch.Tensor,
        coordinates: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> PhysicsTermOutput:
        """Evaluate nonnegativity, spatial gradient smoothness, and temporal continuity diagnostics."""
        p_rate = prediction.squeeze(2)  # [B, T_out, H, W]
        p_norm = p_rate / self.rain_scale

        # 1. Nonnegativity penalty
        neg_violation = F.relu(-p_norm)
        nonneg_loss = masked_mean(neg_violation ** 2, valid_mask[:, -1, 0:1, :, :] if valid_mask is not None else None)

        # 2. Spatial gradient diagnostic (normalized by characteristic length 10 km)
        dx_m, dy_m = compute_grid_spacing_tensors(
            coordinates, coordinate_mode=self.coordinate_mode, earth_radius_m=self.earth_radius
        )
        dp_dx, dp_dy = spatial_gradient_2d(p_norm, dx_m, dy_m, boundary_mode=self.boundary_mode)
        grad_norm_sq = (dp_dx * 1e4) ** 2 + (dp_dy * 1e4) ** 2
        spatial_loss = masked_mean(grad_norm_sq, valid_mask[:, -1, 0:1, :, :] if valid_mask is not None else None)

        # 3. Temporal consistency across forecast horizon T_out
        if p_norm.shape[1] >= 2:
            dp_dt = p_norm[:, 1:, :, :] - p_norm[:, :-1, :, :]
            temporal_loss = masked_mean(dp_dt ** 2, valid_mask[:, -1, 0:1, :, :] if valid_mask is not None else None)
        else:
            temporal_loss = prediction.sum() * 0.0

        total_loss = (
            (nonneg_loss if self.enforce_nonnegative else prediction.sum() * 0.0)
            + self.spatial_smoothness_weight * spatial_loss
            + self.temporal_consistency_weight * temporal_loss
        )

        # Physically valid range check: [0, ~2000 mm/day = 0.0231 kg m-2 s-1]
        physically_valid_mask = (p_rate >= 0.0) & (p_rate <= 0.05) & torch.isfinite(p_rate)
        valid_fraction = float(physically_valid_mask.float().mean().detach().item())

        return PhysicsTermOutput(
            loss=total_loss,
            residual=neg_violation,
            available=True,
            reason="Precipitation physical constraints evaluated.",
            approximation_note="Nonnegativity + spatial/temporal smoothness diagnostics; no artificial rainfall conservation.",
            diagnostics={
                "nonnegative_fraction": float((p_rate >= 0.0).float().mean().detach().item()),
                "physically_valid_fraction": valid_fraction,
                "mean_pred_mm_day": float((p_rate * 86400.0).mean().detach().item()),
                "max_pred_mm_day": float((p_rate * 86400.0).max().detach().item()),
            },
        )
