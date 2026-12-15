"""Physics Module B: Atmospheric mass continuity equation residual.

Mathematical formulation:
    div_h(v_h) + d(omega)/dp = 0
    where div_h(v_h) = du/dx + dv/dy
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch
import torch.nn as nn

from monsoon_pinn.physics.moisture_transport import (
    EARTH_RADIUS_M,
    PhysicsTermOutput,
    compute_grid_spacing_tensors,
    masked_mean,
    spatial_gradient_2d,
)


class AtmosphericContinuityPhysics(nn.Module):
    """Evaluates atmospheric mass continuity residual when multi-level omega is available.

    Strictly refuses to fabricate vertical velocity (omega) when absent.
    """

    def __init__(self, physics_config: Mapping[str, Any]) -> None:
        super().__init__()
        constants = physics_config.get("constants", {})
        geom = physics_config.get("geometry", {})
        scales = physics_config.get("characteristic_scales", {})
        mod_cfg = physics_config.get("modules", {}).get("continuity", {})

        self.earth_radius = float(constants.get("earth_radius", EARTH_RADIUS_M))
        self.coordinate_mode = str(geom.get("coordinate_mode", "spherical"))
        self.boundary_mode = str(geom.get("boundary_mode", "replicate"))
        self.scale = float(scales.get("continuity_div", 1.0e-5))
        self.require_vertical_velocity = bool(mod_cfg.get("require_vertical_velocity", True))

    def forward(
        self,
        coordinates: torch.Tensor,
        u: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        omega: Optional[torch.Tensor] = None,
        pressure_levels_pa: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> PhysicsTermOutput:
        """Compute mass continuity residual div_h(v_h) + d(omega)/dp.

        Args:
            coordinates: [B, 2, H, W]
            u, v: [B, ..., L, H, W] or [B, ..., H, W] (m/s)
            omega: [B, ..., L, H, W] vertical pressure velocity (Pa/s)
            pressure_levels_pa: 1D pressure coordinate tensor [L] in Pa (L >= 2)
        """
        zero = coordinates.sum() * 0.0

        if u is None or v is None:
            return PhysicsTermOutput(
                loss=zero,
                residual=None,
                available=False,
                reason="Horizontal wind components (u, v) are missing.",
            )

        if omega is None or pressure_levels_pa is None or pressure_levels_pa.numel() < 2:
            if self.require_vertical_velocity:
                return PhysicsTermOutput(
                    loss=zero,
                    residual=None,
                    available=False,
                    reason=(
                        "Continuity residual unavailable: vertical pressure velocity (omega) "
                        "or multi-level pressure coordinates are absent (never fabricated)."
                    ),
                )
            return PhysicsTermOutput(
                loss=zero,
                residual=None,
                available=False,
                reason="Vertical velocity omega unavailable; continuity residual skipped.",
            )

        if u.ndim < 4 or omega.shape != u.shape:
            return PhysicsTermOutput(
                loss=zero,
                residual=None,
                available=False,
                reason=f"Shape mismatch or missing pressure level dimension: u={tuple(u.shape)}, omega={tuple(omega.shape)}.",
            )

        dx_m, dy_m = compute_grid_spacing_tensors(
            coordinates, coordinate_mode=self.coordinate_mode, earth_radius_m=self.earth_radius
        )
        du_dx, _ = spatial_gradient_2d(u, dx_m, dy_m, boundary_mode=self.boundary_mode)
        _, dv_dy = spatial_gradient_2d(v, dx_m, dy_m, boundary_mode=self.boundary_mode)
        div_h = du_dx + dv_dy  # [..., L, H, W]

        # Finite-difference d(omega)/dp along pressure axis (-3)
        p = pressure_levels_pa.to(dtype=omega.dtype, device=omega.device)
        l_dim = p.numel()
        if omega.shape[-3] != l_dim:
            return PhysicsTermOutput(
                loss=zero,
                residual=None,
                available=False,
                reason=f"Pressure level count {l_dim} does not match omega axis -3 size {omega.shape[-3]}.",
            )

        domega_dp = torch.zeros_like(omega)
        if l_dim >= 3:
            dp_mid = (p[2:] - p[:-2]).view(*([1] * (omega.ndim - 3)), -1, 1, 1)
            domega_dp[..., 1:-1, :, :] = (omega[..., 2:, :, :] - omega[..., :-2, :, :]) / dp_mid
        domega_dp[..., 0, :, :] = (omega[..., 1, :, :] - omega[..., 0, :, :]) / (p[1] - p[0])
        domega_dp[..., -1, :, :] = (omega[..., -1, :, :] - omega[..., -2, :, :]) / (p[-1] - p[-2])

        residual = div_h + domega_dp
        scaled = residual / self.scale
        mask = valid_mask[:, -1, 0:1, :, :] if valid_mask is not None else None
        loss = masked_mean(scaled ** 2, mask)

        return PhysicsTermOutput(
            loss=loss,
            residual=residual,
            available=True,
            reason="Atmospheric mass continuity residual evaluated.",
            approximation_note="Hydrostatic pressure-coordinate continuity div_h(v_h) + d(omega)/dp.",
            diagnostics={
                "mean_abs_continuity_residual_s_inv": float(masked_mean(residual.abs(), mask).detach().item()),
            },
        )
