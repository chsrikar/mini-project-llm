"""Physics Module A: Atmospheric moisture transport, divergence, and moisture budget residual.

Mathematical formulation:
    F_x = (1 / g) * integral(q * u dp)
    F_y = (1 / g) * integral(q * v dp)
    D_q = dF_x/dx + dF_y/dy
    R_m = dW/dt + div(F) - E + P
    L_moisture = Mean((R_m / scale)^2)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import torch
import torch.nn as nn


EARTH_RADIUS_M = 6371000.0
GRAVITY_MS2 = 9.80665


@dataclass
class PhysicsTermOutput:
    """Standardized output container for every MONSOON-PINN physics module."""

    loss: torch.Tensor
    residual: Optional[torch.Tensor]
    available: bool
    reason: str
    approximation_note: str = ""
    diagnostics: Dict[str, float] = field(default_factory=dict)


def compute_grid_spacing_tensors(
    coordinates: torch.Tensor,
    coordinate_mode: str = "spherical",
    earth_radius_m: float = EARTH_RADIUS_M,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute metric grid spacing (dx, dy) in meters from coordinates [B, 2, H, W].

    Args:
        coordinates: Tensor of shape [B, 2, H, W] where channel 0 is y/lat, channel 1 is x/lon.
        coordinate_mode: 'spherical' (degrees lat/lon) or 'projected' (meters).
    """
    if coordinates.ndim != 4 or coordinates.shape[1] != 2:
        raise ValueError(f"Expected coordinates [B, 2, H, W], got {tuple(coordinates.shape)}.")

    y_coord = coordinates[:, 0:1, :, :]  # [B, 1, H, W]
    x_coord = coordinates[:, 1:2, :, :]

    # Finite difference spacing along H (axis -2) and W (axis -1)
    dy_raw = torch.zeros_like(y_coord)
    dx_raw = torch.zeros_like(x_coord)

    if y_coord.shape[-2] >= 2:
        dy_raw[:, :, 1:-1, :] = 0.5 * (y_coord[:, :, 2:, :] - y_coord[:, :, :-2, :])
        dy_raw[:, :, 0, :] = y_coord[:, :, 1, :] - y_coord[:, :, 0, :]
        dy_raw[:, :, -1, :] = y_coord[:, :, -1, :] - y_coord[:, :, -2, :]

    if x_coord.shape[-1] >= 2:
        dx_raw[:, :, :, 1:-1] = 0.5 * (x_coord[:, :, :, 2:] - x_coord[:, :, :, :-2])
        dx_raw[:, :, :, 0] = x_coord[:, :, :, 1] - x_coord[:, :, :, 0]
        dx_raw[:, :, :, -1] = x_coord[:, :, :, -1] - x_coord[:, :, :, -2]

    if coordinate_mode == "spherical":
        deg_to_rad = torch.pi / 180.0
        lat_rad = y_coord * deg_to_rad
        dy_m = earth_radius_m * torch.abs(dy_raw * deg_to_rad)
        dx_m = earth_radius_m * torch.clamp(torch.cos(lat_rad), min=1e-4) * torch.abs(dx_raw * deg_to_rad)
    elif coordinate_mode == "projected":
        dy_m = torch.abs(dy_raw)
        dx_m = torch.abs(dx_raw)
    else:
        raise ValueError(f"Unsupported coordinate_mode '{coordinate_mode}'. Use 'spherical' or 'projected'.")

    return torch.clamp(dx_m, min=1.0), torch.clamp(dy_m, min=1.0)


def spatial_gradient_2d(
    field: torch.Tensor,
    dx_m: torch.Tensor,
    dy_m: torch.Tensor,
    boundary_mode: str = "replicate",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute differentiable spatial partial derivatives (df/dx, df/dy) on [..., H, W].

    Uses 2nd-order central differences in the interior and 1st-order one-sided differences at boundaries.
    """
    if field.ndim < 2:
        raise ValueError(f"Expected field with >=2 dims [..., H, W], got {tuple(field.shape)}.")
    h, w = field.shape[-2], field.shape[-1]
    if h < 2 or w < 2:
        raise ValueError(f"Spatial derivatives require H>=2 and W>=2, got H={h}, W={w}.")

    # Broadcast dx_m, dy_m [B, 1, H, W] to field shape [B, ..., H, W]
    while dx_m.ndim < field.ndim:
        dx_m = dx_m.unsqueeze(1)
        dy_m = dy_m.unsqueeze(1)

    df_dx = torch.zeros_like(field)
    df_dy = torch.zeros_like(field)

    # Interior central differences
    if w >= 3:
        df_dx[..., :, 1:-1] = (field[..., :, 2:] - field[..., :, :-2]) / (2.0 * dx_m[..., :, 1:-1])
    if h >= 3:
        df_dy[..., 1:-1, :] = (field[..., 2:, :] - field[..., :-2, :]) / (2.0 * dy_m[..., 1:-1, :])

    if boundary_mode == "replicate":
        df_dx[..., :, 0] = (field[..., :, 1] - field[..., :, 0]) / dx_m[..., :, 0]
        df_dx[..., :, -1] = (field[..., :, -1] - field[..., :, -2]) / dx_m[..., :, -1]
        df_dy[..., 0, :] = (field[..., 1, :] - field[..., 0, :]) / dy_m[..., 0, :]
        df_dy[..., -1, :] = (field[..., -1, :] - field[..., -2, :]) / dy_m[..., -1, :]
    elif boundary_mode == "zero_grad_interior_only":
        pass  # Boundaries remain 0 and should be masked in interior-only loss if chosen
    else:
        raise ValueError(f"Unsupported boundary_mode '{boundary_mode}'.")

    return df_dx, df_dy


def masked_mean(tensor: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute mean over valid entries safely without dividing by zero."""
    if mask is None:
        return tensor.mean()
    m = mask.to(dtype=tensor.dtype, device=tensor.device)
    while m.ndim < tensor.ndim:
        m = m.unsqueeze(1)
    m = m.expand_as(tensor)
    denom = torch.clamp(m.sum(), min=1.0)
    return (tensor * m).sum() / denom


class MoistureTransportPhysics(nn.Module):
    """Computes atmospheric horizontal moisture flux divergence and moisture budget residual."""

    def __init__(self, physics_config: Mapping[str, Any]) -> None:
        super().__init__()
        constants = physics_config.get("constants", {})
        geom = physics_config.get("geometry", {})
        scales = physics_config.get("characteristic_scales", {})
        mod_cfg = physics_config.get("modules", {}).get("moisture_transport", {})

        self.gravity = float(constants.get("gravity", GRAVITY_MS2))
        self.earth_radius = float(constants.get("earth_radius", EARTH_RADIUS_M))
        self.coordinate_mode = str(geom.get("coordinate_mode", "spherical"))
        self.boundary_mode = str(geom.get("boundary_mode", "replicate"))
        self.scale = float(scales.get("moisture_flux_div", 1.0e-4))

        self.require_evaporation = bool(mod_cfg.get("require_evaporation", False))
        self.require_tcwv = bool(mod_cfg.get("require_column_water_vapor", False))
        self.use_precomputed_divergence = bool(mod_cfg.get("use_precomputed_divergence", True))
        self.allow_single_level = bool(mod_cfg.get("allow_single_level_approximation", True))
        self.pressure_thickness_pa = float(mod_cfg.get("pressure_thickness_pa", 30000.0))

    def compute_fluxes(
        self,
        q: torch.Tensor,
        u: torch.Tensor,
        v: torch.Tensor,
        pressure_levels_pa: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """Compute vertically integrated moisture flux (F_x, F_y) in kg m-1 s-1.

        If multi-level fields [B, ..., L, H, W] and `pressure_levels_pa` [L] are supplied,
        performs trapezoidal vertical integration (1/g) * int(q * u dp).
        Otherwise uses explicit single-level effective depth approximation if allowed.
        """
        if pressure_levels_pa is not None and q.ndim >= 4 and pressure_levels_pa.numel() >= 2:
            # Assume vertical pressure axis is -3: [..., L, H, W]
            qu = q * u
            qv = q * v
            p = pressure_levels_pa.to(dtype=q.dtype, device=q.device)
            dp = torch.abs(p[1:] - p[:-1]).view(*([1] * (q.ndim - 3)), -1, 1, 1)
            fx = (0.5 * (qu[..., 1:, :, :] + qu[..., :-1, :, :]) * dp).sum(dim=-3) / self.gravity
            fy = (0.5 * (qv[..., 1:, :, :] + qv[..., :-1, :, :]) * dp).sum(dim=-3) / self.gravity
            return fx, fy, "multi_level_pressure_integral"

        if not self.allow_single_level:
            raise ValueError(
                "Multi-level pressure fields unavailable and allow_single_level_approximation=False."
            )
        factor = self.pressure_thickness_pa / self.gravity
        return factor * q * u, factor * q * v, (
            f"single_level_effective_depth(dp={self.pressure_thickness_pa:.0f}Pa)"
        )

    def forward(
        self,
        prediction: torch.Tensor,
        coordinates: torch.Tensor,
        u: Optional[torch.Tensor] = None,
        v: Optional[torch.Tensor] = None,
        q: Optional[torch.Tensor] = None,
        evaporation: Optional[torch.Tensor] = None,
        tcwv: Optional[torch.Tensor] = None,
        moisture_flux_divergence: Optional[torch.Tensor] = None,
        dw_dt: Optional[torch.Tensor] = None,
        pressure_levels_pa: Optional[torch.Tensor] = None,
        dt_seconds: float = 86400.0,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> PhysicsTermOutput:
        """Evaluate moisture budget residual R_m = dW/dt + div(F) - E + P.

        Args:
            prediction: Predicted precipitation rate P [B, T_out, 1, H, W] in kg m-2 s-1.
            coordinates: Grid coordinates [B, 2, H, W].
            u, v, q: Wind (m/s) and specific humidity (kg/kg) when computing divergence via finite diffs.
            evaporation: Optional surface evaporation E (kg m-2 s-1, positive upward).
            tcwv: Optional column water vapor W [B, T, H, W] (kg m-2) for dW/dt.
            moisture_flux_divergence: Optional precomputed ERA5 moisture flux divergence (kg m-2 s-1).
            dw_dt: Optional precomputed dW/dt = (tcwv_end - tcwv_start) / 86400 (kg m-2 s-1).
        """
        zero = prediction.sum() * 0.0

        if self.require_evaporation and evaporation is None:
            return PhysicsTermOutput(
                loss=zero,
                residual=None,
                available=False,
                reason="require_evaporation=True, but surface evaporation E is unavailable.",
            )

        if self.require_tcwv and dw_dt is None and (tcwv is None or tcwv.shape[1] < 2):
            return PhysicsTermOutput(
                loss=zero,
                residual=None,
                available=False,
                reason="require_column_water_vapor=True, but dW/dt or multi-step TCWV is unavailable.",
            )

        if self.use_precomputed_divergence and moisture_flux_divergence is not None:
            div_f = moisture_flux_divergence
            if div_f.ndim == 5 and div_f.shape[2] == 1:
                div_f = div_f.squeeze(2)
            elif div_f.ndim == 3:
                div_f = div_f.unsqueeze(1)
            flux_note = "precomputed_era5_moisture_flux_divergence"
        else:
            if u is None or v is None or q is None:
                return PhysicsTermOutput(
                    loss=zero,
                    residual=None,
                    available=False,
                    reason="Missing required moisture transport variables (u, v, q) or precomputed divergence.",
                )
            try:
                fx, fy, flux_note = self.compute_fluxes(q, u, v, pressure_levels_pa=pressure_levels_pa)
            except ValueError as exc:
                return PhysicsTermOutput(loss=zero, residual=None, available=False, reason=str(exc))

            dx_m, dy_m = compute_grid_spacing_tensors(
                coordinates, coordinate_mode=self.coordinate_mode, earth_radius_m=self.earth_radius
            )
            dfx_dx, _ = spatial_gradient_2d(fx, dx_m, dy_m, boundary_mode=self.boundary_mode)
            _, dfy_dy = spatial_gradient_2d(fy, dx_m, dy_m, boundary_mode=self.boundary_mode)
            div_f = dfx_dx + dfy_dy  # [B, ..., H, W]

        # Align shapes against prediction [B, T_out, 1, H, W] -> squeeze channel -> [B, T_out, H, W]
        p_rate = prediction.squeeze(2)
        if div_f.ndim == 3:
            div_f = div_f.unsqueeze(1)
        if div_f.shape[1] == 1 and p_rate.shape[1] > 1:
            div_f = div_f.expand(-1, p_rate.shape[1], -1, -1)
        elif div_f.shape[1] > p_rate.shape[1]:
            div_f = div_f[:, -p_rate.shape[1] :, :, :]

        omitted: List[str] = []
        if dw_dt is not None:
            dw_dt_t = dw_dt.squeeze(2) if (dw_dt.ndim == 5 and dw_dt.shape[2] == 1) else (
                dw_dt.unsqueeze(1) if dw_dt.ndim == 3 else dw_dt
            )
            if dw_dt_t.shape[1] == 1 and p_rate.shape[1] > 1:
                dw_dt_t = dw_dt_t.expand_as(p_rate)
            dw_dt_val = dw_dt_t
        elif tcwv is not None and tcwv.shape[1] >= 2:
            dw_dt_val = (tcwv[:, -1:, :, :] - tcwv[:, -2:-1, :, :]) / max(dt_seconds, 1.0)
            dw_dt_val = dw_dt_val.expand_as(p_rate)
        else:
            dw_dt_val = torch.zeros_like(p_rate)
            omitted.append("dW/dt (column water vapor tendency unavailable)")

        if evaporation is not None:
            e_rate = evaporation.squeeze(2) if (evaporation.ndim == 5 and evaporation.shape[2] == 1) else (
                evaporation.unsqueeze(1) if evaporation.ndim == 3 else evaporation
            )
            if e_rate.shape[1] == 1 and p_rate.shape[1] > 1:
                e_rate = e_rate.expand_as(p_rate)
        else:
            e_rate = torch.zeros_like(p_rate)
            omitted.append("E (surface evaporation unavailable)")

        # R_m = dW/dt + div(F) - E + P
        residual = dw_dt_val + div_f - e_rate + p_rate
        scaled_residual = residual / self.scale

        if valid_mask is not None:
            if valid_mask.ndim == 5 and valid_mask.shape[1] == p_rate.shape[1]:
                mask_4d = valid_mask[:, :, 0, :, :]
            else:
                mask_4d = valid_mask[:, -1, 0:1, :, :]
        else:
            mask_4d = None
        loss = masked_mean(scaled_residual ** 2, mask_4d)

        note = flux_note
        if omitted:
            note += f"; omitted_terms={omitted}"

        return PhysicsTermOutput(
            loss=loss,
            residual=residual,
            available=True,
            reason="Moisture transport budget evaluated.",
            approximation_note=note,
            diagnostics={
                "mean_abs_residual_kg_m2_s": float(masked_mean(residual.abs(), mask_4d).detach().item()),
                "mean_flux_div_kg_m2_s": float(masked_mean(div_f, mask_4d).detach().item()),
            },
        )
