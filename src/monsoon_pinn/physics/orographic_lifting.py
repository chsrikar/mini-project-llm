"""Physics Module C: Western Ghats orographic lifting and wind-terrain interactions.

Kinematic approximation:
    w_oro = u * (dh/dx) + v * (dh/dy)
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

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


class OrographicLiftingPhysics(nn.Module):
    """Kinematic terrain-following vertical velocity, upslope moisture flux, and windward/leeward diagnostics.

    Scientific note:
        w_oro is a kinematic approximation, NOT a complete dynamical precipitation equation.
        This module never equates w_oro directly with rainfall; instead, it computes
        diagnostics and an optional soft physical consistency regularizer.
    """

    def __init__(self, physics_config: Mapping[str, Any]) -> None:
        super().__init__()
        constants = physics_config.get("constants", {})
        geom = physics_config.get("geometry", {})
        scales = physics_config.get("characteristic_scales", {})
        mod_cfg = physics_config.get("modules", {}).get("orographic_lifting", {})

        self.earth_radius = float(constants.get("earth_radius", EARTH_RADIUS_M))
        self.coordinate_mode = str(geom.get("coordinate_mode", "spherical"))
        self.boundary_mode = str(geom.get("boundary_mode", "replicate"))
        self.uplift_scale = float(scales.get("orographic_uplift", 0.1))
        self.rain_scale = float(scales.get("rainfall_rate", 1.0e-4))
        self.windward_threshold = float(mod_cfg.get("windward_threshold_ms", 0.01))
        self.use_upslope_moisture = bool(mod_cfg.get("use_upslope_moisture_flux", True))

    def compute_orographic_fields(
        self,
        elevation_m: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        coordinates: torch.Tensor,
        q: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Compute terrain gradients, kinematic uplift w_oro, upslope moisture flux, and windward/leeward masks."""
        dx_m, dy_m = compute_grid_spacing_tensors(
            coordinates, coordinate_mode=self.coordinate_mode, earth_radius_m=self.earth_radius
        )
        dh_dx, dh_dy = spatial_gradient_2d(elevation_m, dx_m, dy_m, boundary_mode=self.boundary_mode)

        # Broadcast terrain gradient [B, 1, H, W] against wind [B, ..., H, W]
        if u.ndim == 4 and dh_dx.ndim == 4 and u.shape[1] != dh_dx.shape[1]:
            dh_dx = dh_dx.expand_as(u)
            dh_dy = dh_dy.expand_as(v)

        w_oro = u * dh_dx + v * dh_dy  # m s-1
        windward_mask = w_oro > self.windward_threshold
        leeward_mask = w_oro < -self.windward_threshold

        out: Dict[str, torch.Tensor] = {
            "dh_dx": dh_dx,
            "dh_dy": dh_dy,
            "w_oro": w_oro,
            "windward_mask": windward_mask,
            "leeward_mask": leeward_mask,
        }
        if q is not None:
            out["upslope_moisture_flux"] = q * F.relu(w_oro)
        return out

    def forward(
        self,
        prediction: torch.Tensor,
        elevation_m: Optional[torch.Tensor],
        u: Optional[torch.Tensor],
        v: Optional[torch.Tensor],
        coordinates: torch.Tensor,
        q: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> PhysicsTermOutput:
        """Evaluate soft orographic diagnostic consistency constraint.

        Soft constraint rationale:
            Under strong downslope (leeward) subsidence (w_oro < -threshold) with steep descending flow,
            extreme unforced convective rain over dry leeward shadow zones is softly discouraged,
            while windward moist upslope zones are not forced to equal w_oro.
        """
        zero = prediction.sum() * 0.0
        if elevation_m is None or u is None or v is None:
            return PhysicsTermOutput(
                loss=zero,
                residual=None,
                available=False,
                reason="Orographic lifting requires elevation, u, and v fields.",
            )

        fields = self.compute_orographic_fields(
            elevation_m=elevation_m, u=u, v=v, coordinates=coordinates, q=q
        )
        w_oro = fields["w_oro"]
        p_rate = prediction.squeeze(2)  # [B, T_out, H, W]

        if w_oro.ndim == 4 and w_oro.shape[1] == 1 and p_rate.shape[1] > 1:
            w_oro_aligned = w_oro.expand_as(p_rate)
        elif w_oro.ndim == 4 and w_oro.shape[1] > p_rate.shape[1]:
            w_oro_aligned = w_oro[:, -p_rate.shape[1] :, :, :]
        else:
            w_oro_aligned = w_oro

        # Soft leeward-subsidence weighting: stronger downslope subsidence softly weights excess rainfall residual
        subsidence_strength = F.relu(-w_oro_aligned - self.windward_threshold) / self.uplift_scale
        soft_residual = torch.clamp(subsidence_strength, max=2.0) * (p_rate / self.rain_scale)

        if self.use_upslope_moisture and "upslope_moisture_flux" in fields:
            upslope_q = fields["upslope_moisture_flux"]
            mean_upslope = float(upslope_q.mean().detach().item())
        else:
            mean_upslope = 0.0

        mask = valid_mask[:, -1, 0:1, :, :] if valid_mask is not None else None
        loss = masked_mean(soft_residual ** 2, mask)

        windward_frac = float(fields["windward_mask"].float().mean().detach().item())
        leeward_frac = float(fields["leeward_mask"].float().mean().detach().item())

        return PhysicsTermOutput(
            loss=loss,
            residual=soft_residual,
            available=True,
            reason="Kinematic orographic lifting diagnostic evaluated.",
            approximation_note=(
                "Kinematic approximation w_oro = u*dh/dx + v*dh/dy; soft leeward subsidence penalty only "
                "(does not equate uplift directly to rainfall)."
            ),
            diagnostics={
                "mean_w_oro_ms": float(w_oro.mean().detach().item()),
                "windward_fraction": windward_frac,
                "leeward_fraction": leeward_frac,
                "mean_upslope_moisture_flux": mean_upslope,
            },
        )
