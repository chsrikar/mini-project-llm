"""Physics Module D: Thermodynamic saturation consistency and moisture diagnostics.

Formulations:
    Bolton (1980): e_s(T) = 611.2 * exp(17.67 * (T - 273.15) / (T - 29.65))  [Pa]
    Saturation specific humidity: q_s(T, P) = eps * e_s / (P - (1 - eps) * e_s)
    where eps = R_d / R_v ~= 0.62198.
"""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from monsoon_pinn.physics.moisture_transport import PhysicsTermOutput, masked_mean


class ThermodynamicsPhysics(nn.Module):
    """Thermodynamic saturation-humidity diagnostics and soft consistency constraints."""

    def __init__(self, physics_config: Mapping[str, Any]) -> None:
        super().__init__()
        constants = physics_config.get("constants", {})
        scales = physics_config.get("characteristic_scales", {})
        mod_cfg = physics_config.get("modules", {}).get("thermodynamics", {})

        self.rd = float(constants.get("gas_constant_dry_air", 287.058))
        self.rv = float(constants.get("gas_constant_water_vapor", 461.5))
        self.eps_ratio = self.rd / self.rv
        self.formulation = str(mod_cfg.get("saturation_formulation", "bolton_1980")).lower().strip()
        self.enforce_rh_bounds = bool(mod_cfg.get("enforce_rh_bounds", True))
        self.rh_scale = float(scales.get("thermodynamic_rh", 1.0))
        self.rain_scale = float(scales.get("rainfall_rate", 1.0e-4))

    def saturation_vapor_pressure_pa(self, temperature_k: torch.Tensor) -> torch.Tensor:
        """Compute saturation vapor pressure e_s in Pa from temperature T in Kelvin."""
        t_c = temperature_k - 273.15
        if self.formulation == "bolton_1980":
            # Bolton (1980) Monthly Weather Review 108, 1046-1053
            denom = torch.clamp(temperature_k - 29.65, min=10.0)
            return 611.2 * torch.exp(17.67 * t_c / denom)
        if self.formulation == "magnus_tetens":
            denom = torch.clamp(t_c + 237.3, min=10.0)
            return 610.78 * torch.exp(17.27 * t_c / denom)
        raise ValueError(f"Unsupported saturation formulation '{self.formulation}'.")

    def saturation_specific_humidity(
        self,
        temperature_k: torch.Tensor,
        pressure_pa: torch.Tensor,
    ) -> torch.Tensor:
        """Compute saturation specific humidity q_s (kg kg-1) from T (K) and P (Pa)."""
        es = self.saturation_vapor_pressure_pa(temperature_k)
        denom = torch.clamp(pressure_pa - (1.0 - self.eps_ratio) * es, min=100.0)
        return self.eps_ratio * es / denom

    def forward(
        self,
        prediction: torch.Tensor,
        temperature_k: Optional[torch.Tensor],
        pressure_pa: Optional[torch.Tensor],
        q: Optional[torch.Tensor],
        rh: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> PhysicsTermOutput:
        """Evaluate thermodynamic saturation consistency and dry-air precipitation constraint.

        Checks:
        1. Physical unit sanity (T in K > 150, P in Pa > 1000).
        2. Diagnostic consistency between q / q_s(T, P) and observed RH (if provided).
        3. Soft moisture-availability guard: heavy precipitation is discouraged under extremely dry
           atmospheric conditions (RH_diag < 0.25) without imposing monotonic rainfall=f(T,RH) rules.
        """
        zero = prediction.sum() * 0.0
        if temperature_k is None or pressure_pa is None or q is None:
            return PhysicsTermOutput(
                loss=zero,
                residual=None,
                available=False,
                reason="Thermodynamic diagnostics require T (K), P (Pa), and q (kg/kg).",
            )

        if float(temperature_k.min().detach().item()) < 150.0 or float(pressure_pa.min().detach().item()) < 1000.0:
            return PhysicsTermOutput(
                loss=zero,
                residual=None,
                available=False,
                reason=(
                    "Unit validation failed in ThermodynamicsPhysics: expected T in Kelvin (>150 K) "
                    "and P in Pascals (>1000 Pa)."
                ),
            )

        qs = self.saturation_specific_humidity(temperature_k, pressure_pa)
        rh_diag = q / torch.clamp(qs, min=1e-7)  # dimensionless

        # Soft moisture deficit penalty only for unphysical rainfall in very dry air (RH_diag < 0.25)
        p_rate = prediction.squeeze(2)
        rh_aligned = rh_diag
        if rh_aligned.ndim == 4 and rh_aligned.shape[1] == 1 and p_rate.shape[1] > 1:
            rh_aligned = rh_aligned.expand_as(p_rate)
        elif rh_aligned.ndim == 4 and rh_aligned.shape[1] > p_rate.shape[1]:
            rh_aligned = rh_aligned[:, -p_rate.shape[1] :, :, :]

        dry_deficit = F.relu(0.25 - rh_aligned) / 0.25
        dry_rain_residual = dry_deficit * (p_rate / self.rain_scale)

        mask = valid_mask[:, -1, 0:1, :, :] if valid_mask is not None else None
        loss = masked_mean(dry_rain_residual ** 2, mask)

        diagnostics: dict[str, float] = {
            "mean_qs_kg_kg": float(qs.mean().detach().item()),
            "mean_rh_diagnostic": float(rh_diag.mean().detach().item()),
            "supersaturated_fraction": float((rh_diag > 1.05).float().mean().detach().item()),
        }
        if rh is not None:
            rh_diff = torch.abs(rh_diag - rh)
            diagnostics["mean_abs_rh_consistency_error"] = float(rh_diff.mean().detach().item())

        return PhysicsTermOutput(
            loss=loss,
            residual=dry_rain_residual,
            available=True,
            reason="Thermodynamic saturation diagnostic evaluated.",
            approximation_note=f"Saturation vapor pressure via {self.formulation}; dry-air precipitation guard only.",
            diagnostics=diagnostics,
        )
