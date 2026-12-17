"""Unified physics residual evaluator and independent physical consistency diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn

from monsoon_pinn.physics.continuity import AtmosphericContinuityPhysics
from monsoon_pinn.physics.moisture_transport import MoistureTransportPhysics, PhysicsTermOutput
from monsoon_pinn.physics.orographic_lifting import OrographicLiftingPhysics
from monsoon_pinn.physics.precipitation_constraints import PrecipitationConstraintsPhysics
from monsoon_pinn.physics.thermodynamics import ThermodynamicsPhysics


@dataclass
class PhysicsEvaluationBundle:
    """Complete bundle of physics losses, availability status, and independent diagnostics."""

    losses: Dict[str, torch.Tensor]
    outputs: Dict[str, PhysicsTermOutput]
    available_modules: Dict[str, bool]
    diagnostics: Dict[str, float] = field(default_factory=dict)


class PhysicsLossEvaluator(nn.Module):
    """Evaluates all switchable physics modules (A-E) using explicit physical inputs or batch extraction."""

    def __init__(
        self,
        physics_config: Mapping[str, Any],
        atmosphere_channel_map: Optional[Mapping[str, int]] = None,
        terrain_channel_map: Optional[Mapping[str, int]] = None,
    ) -> None:
        super().__init__()
        self.physics_config = dict(physics_config)
        self.modules_cfg = physics_config.get("modules", {})
        self.custom_atm_map = dict(atmosphere_channel_map) if atmosphere_channel_map is not None else None
        self.atm_map_6 = {"u": 0, "v": 1, "q": 2, "T": 3, "RH": 4, "P": 5}
        # 21-channel layout: u(850,700,500), v(850,700,500), q(850,700,500), T(850,700,500), RH(850,700,500), sp, tcwv, viwve, viwvn, E_past, div_f_past
        self.atm_map_21 = {"u": 0, "v": 3, "q": 6, "T": 9, "RH": 12, "P": 15}
        self.ter_map = dict(terrain_channel_map or {"elevation": 0, "slope": 1, "aspect": 2})

        self.moisture_mod = MoistureTransportPhysics(physics_config)
        self.continuity_mod = AtmosphericContinuityPhysics(physics_config)
        self.orographic_mod = OrographicLiftingPhysics(physics_config)
        self.thermo_mod = ThermodynamicsPhysics(physics_config)
        self.precip_mod = PrecipitationConstraintsPhysics(physics_config)

    def _is_enabled(self, module_name: str) -> bool:
        return bool(self.modules_cfg.get(module_name, {}).get("enabled", False))

    def _extract_atm_var(
        self,
        atmosphere: Optional[torch.Tensor],
        var_name: str,
        physical_vars: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Optional[torch.Tensor]:
        if physical_vars and var_name in physical_vars:
            return physical_vars[var_name]
        if atmosphere is not None:
            atm_map = (
                self.custom_atm_map
                if self.custom_atm_map is not None
                else (self.atm_map_21 if atmosphere.shape[2] == 21 else self.atm_map_6)
            )
            if var_name in atm_map:
                idx = atm_map[var_name]
                if idx < atmosphere.shape[2]:
                    # Take latest time step [B, 1, H, W]
                    return atmosphere[:, -1:, idx, :, :]
        return None

    def _extract_terrain_var(
        self,
        terrain: Optional[torch.Tensor],
        var_name: str,
        physical_vars: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> Optional[torch.Tensor]:
        if physical_vars and var_name in physical_vars:
            return physical_vars[var_name]
        if terrain is not None and var_name in self.ter_map:
            idx = self.ter_map[var_name]
            if idx < terrain.shape[1]:
                return terrain[:, idx : idx + 1, :, :]
        return None

    def forward(
        self,
        prediction: torch.Tensor,
        batch: Mapping[str, Any],
        physical_vars: Optional[Mapping[str, torch.Tensor]] = None,
    ) -> PhysicsEvaluationBundle:
        """Compute all enabled physics residuals and independent diagnostics.

        Note: `physical_vars` allows passing unnormalized SI physical fields when `batch["atmosphere"]`
        has been normalized for the neural network, ensuring physics equations always operate in SI units.
        """
        coordinates = batch["coordinates"]
        atmosphere = batch.get("atmosphere")
        terrain = batch.get("terrain")
        loss_mask = batch.get("target_mask") if batch.get("target_mask") is not None else batch.get("valid_mask")
        pvars = physical_vars if physical_vars is not None else (batch.get("physical_vars") or {})

        u = self._extract_atm_var(atmosphere, "u", pvars)
        v = self._extract_atm_var(atmosphere, "v", pvars)
        q = self._extract_atm_var(atmosphere, "q", pvars)
        t_k = self._extract_atm_var(atmosphere, "T", pvars)
        rh = self._extract_atm_var(atmosphere, "RH", pvars)
        p_pa = self._extract_atm_var(atmosphere, "P", pvars)
        omega = pvars.get("omega")
        p_levels = pvars.get("pressure_levels_pa")
        evaporation = pvars.get("E")
        tcwv = pvars.get("tcwv")
        div_f = pvars.get("moisture_flux_divergence", pvars.get("div_f"))
        dw_dt = pvars.get("dw_dt")
        elevation = self._extract_terrain_var(terrain, "elevation", pvars)

        outputs: Dict[str, PhysicsTermOutput] = {}
        zero = prediction.sum() * 0.0

        # Module A: Moisture transport
        if self._is_enabled("moisture_transport"):
            outputs["moisture"] = self.moisture_mod(
                prediction=prediction,
                coordinates=coordinates,
                u=u,
                v=v,
                q=q,
                evaporation=evaporation,
                tcwv=tcwv,
                moisture_flux_divergence=div_f,
                dw_dt=dw_dt,
                pressure_levels_pa=p_levels,
                valid_mask=loss_mask,
            )
        else:
            outputs["moisture"] = PhysicsTermOutput(loss=zero, residual=None, available=False, reason="Disabled in config.")

        # Module B: Continuity
        if self._is_enabled("continuity"):
            outputs["continuity"] = self.continuity_mod(
                coordinates=coordinates,
                u=pvars.get("u_levels", u),
                v=pvars.get("v_levels", v),
                omega=omega,
                pressure_levels_pa=p_levels,
                valid_mask=loss_mask,
            )
        else:
            outputs["continuity"] = PhysicsTermOutput(loss=zero, residual=None, available=False, reason="Disabled in config.")

        # Module C: Orographic lifting
        if self._is_enabled("orographic_lifting"):
            outputs["orographic"] = self.orographic_mod(
                prediction=prediction,
                elevation_m=elevation,
                u=u,
                v=v,
                coordinates=coordinates,
                q=q,
                valid_mask=loss_mask,
            )
        else:
            outputs["orographic"] = PhysicsTermOutput(loss=zero, residual=None, available=False, reason="Disabled in config.")

        # Module D: Thermodynamics
        if self._is_enabled("thermodynamics"):
            outputs["thermodynamic"] = self.thermo_mod(
                prediction=prediction,
                temperature_k=t_k,
                pressure_pa=p_pa,
                q=q,
                rh=rh,
                valid_mask=loss_mask,
            )
        else:
            outputs["thermodynamic"] = PhysicsTermOutput(loss=zero, residual=None, available=False, reason="Disabled in config.")

        # Module E: Precipitation constraints
        if self._is_enabled("precipitation_constraints"):
            outputs["precipitation"] = self.precip_mod(
                prediction=prediction,
                coordinates=coordinates,
                valid_mask=loss_mask,
            )
        else:
            outputs["precipitation"] = PhysicsTermOutput(loss=zero, residual=None, available=False, reason="Disabled in config.")

        losses = {k: out.loss for k, out in outputs.items()}
        avail = {k: out.available for k, out in outputs.items()}
        diags: Dict[str, float] = {}
        for mod_name, out in outputs.items():
            for dk, dv in out.diagnostics.items():
                diags[f"{mod_name}/{dk}"] = dv

        return PhysicsEvaluationBundle(
            losses=losses,
            outputs=outputs,
            available_modules=avail,
            diagnostics=diags,
        )
