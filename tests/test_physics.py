"""Mathematical and differentiability unit tests for all physics modules."""

from __future__ import annotations

import torch

from monsoon_pinn.physics.continuity import AtmosphericContinuityPhysics
from monsoon_pinn.physics.moisture_transport import (
    MoistureTransportPhysics,
    compute_grid_spacing_tensors,
    spatial_gradient_2d,
)
from monsoon_pinn.physics.orographic_lifting import OrographicLiftingPhysics
from monsoon_pinn.physics.physics_loss import PhysicsLossEvaluator
from monsoon_pinn.physics.precipitation_constraints import PrecipitationConstraintsPhysics
from monsoon_pinn.physics.thermodynamics import ThermodynamicsPhysics
from monsoon_pinn.utils.config import load_config_bundle


def _projected_coords(b: int = 1, h: int = 10, w: int = 12, spacing_m: float = 1000.0) -> torch.Tensor:
    y = torch.arange(h, dtype=torch.float32).view(1, 1, h, 1).expand(b, 1, h, w) * spacing_m
    x = torch.arange(w, dtype=torch.float32).view(1, 1, 1, w).expand(b, 1, h, w) * spacing_m
    return torch.cat([y, x], dim=1)


def test_finite_difference_exact_on_linear_field() -> None:
    coords = _projected_coords(b=1, h=8, w=10, spacing_m=500.0)
    dx_m, dy_m = compute_grid_spacing_tensors(coords, coordinate_mode="projected")
    assert torch.allclose(dx_m, torch.full_like(dx_m, 500.0))
    assert torch.allclose(dy_m, torch.full_like(dy_m, 500.0))

    y = coords[:, 0:1]
    x = coords[:, 1:2]
    field = 3.5 * x - 2.0 * y + 7.0
    df_dx, df_dy = spatial_gradient_2d(field, dx_m, dy_m)
    assert torch.allclose(df_dx, torch.full_like(df_dx, 3.5), atol=1e-4)
    assert torch.allclose(df_dy, torch.full_like(df_dy, -2.0), atol=1e-4)


def test_moisture_transport_and_gradient_propagation() -> None:
    cfg = load_config_bundle("configs")
    phys_cfg = dict(cfg.physics)
    phys_cfg["geometry"] = {"coordinate_mode": "projected", "boundary_mode": "replicate"}
    mod = MoistureTransportPhysics(phys_cfg)

    coords = _projected_coords(b=1, h=8, w=8, spacing_m=1000.0)
    pred = torch.full((1, 2, 1, 8, 8), 1e-4, requires_grad=True)
    u = torch.full((1, 1, 8, 8), 5.0)
    v = torch.full((1, 1, 8, 8), 2.0)
    q = torch.full((1, 1, 8, 8), 0.015)

    out = mod(prediction=pred, coordinates=coords, u=u, v=v, q=q)
    assert out.available is True
    assert "single_level_effective_depth" in out.approximation_note
    out.loss.backward()
    assert pred.grad is not None and torch.all(torch.isfinite(pred.grad))

    # Strict require_evaporation guard
    phys_cfg_strict = {
        **phys_cfg,
        "modules": {
            **phys_cfg["modules"],
            "moisture_transport": {**phys_cfg["modules"]["moisture_transport"], "require_evaporation": True},
        },
    }
    mod_strict = MoistureTransportPhysics(phys_cfg_strict)
    out_strict = mod_strict(prediction=pred.detach(), coordinates=coords, u=u, v=v, q=q, evaporation=None)
    assert out_strict.available is False


def test_continuity_zero_residual_and_missing_omega_guard() -> None:
    cfg = load_config_bundle("configs")
    phys_cfg = {**cfg.physics, "geometry": {"coordinate_mode": "projected", "boundary_mode": "replicate"}}
    cont = AtmosphericContinuityPhysics(phys_cfg)
    coords = _projected_coords(b=1, h=6, w=6, spacing_m=1000.0)

    # Missing omega -> must report unavailable
    res_missing = cont(coordinates=coords, u=torch.zeros(1, 1, 6, 6), v=torch.zeros(1, 1, 6, 6))
    assert res_missing.available is False

    # Construct exact divergence-free 3D flow: du/dx = 1e-4, dv/dy = 0, d(omega)/dp = -1e-4 => residual == 0
    x = coords[:, 1:2].unsqueeze(2).expand(1, 1, 3, 6, 6)
    p_levels = torch.tensor([100000.0, 85000.0, 70000.0])
    u = 1e-4 * x
    v = torch.zeros_like(u)
    omega = -1e-4 * p_levels.view(1, 1, 3, 1, 1).expand(1, 1, 3, 6, 6)
    res_exact = cont(coordinates=coords, u=u, v=v, omega=omega, pressure_levels_pa=p_levels)
    assert res_exact.available is True
    assert float(res_exact.loss.item()) < 1e-8


def test_orographic_lifting_and_thermodynamics_and_precip() -> None:
    cfg = load_config_bundle("configs")
    phys_cfg = {**cfg.physics, "geometry": {"coordinate_mode": "projected", "boundary_mode": "replicate"}}
    coords = _projected_coords(b=1, h=8, w=8, spacing_m=1000.0)
    x = coords[:, 1:2]
    elev = 0.05 * x  # dh/dx = 0.05 (rising eastward like Western Ghats)
    u_windward = torch.full((1, 1, 8, 8), 10.0)  # w_oro = 0.5 m/s > 0
    v_zero = torch.zeros((1, 1, 8, 8))

    oro = OrographicLiftingPhysics(phys_cfg)
    fields = oro.compute_orographic_fields(elev, u_windward, v_zero, coords)
    assert torch.allclose(fields["w_oro"], torch.full_like(fields["w_oro"], 0.5), atol=1e-4)
    assert fields["windward_mask"].all()

    thermo = ThermodynamicsPhysics(phys_cfg)
    t_k = torch.full((1, 1, 8, 8), 300.0)
    p_pa = torch.full((1, 1, 8, 8), 100000.0)
    q = torch.full((1, 1, 8, 8), 0.015)
    pred = torch.full((1, 2, 1, 8, 8), 1e-4, requires_grad=True)
    t_out = thermo(pred, temperature_k=t_k, pressure_pa=p_pa, q=q)
    assert t_out.available is True

    # Invalid Celsius temperature caught by unit check
    t_bad = thermo(pred, temperature_k=torch.full((1, 1, 8, 8), 27.0), pressure_pa=p_pa, q=q)
    assert t_bad.available is False

    precip = PrecipitationConstraintsPhysics(phys_cfg)
    p_out = precip(pred, coordinates=coords)
    assert p_out.diagnostics["nonnegative_fraction"] == 1.0

    evaluator = PhysicsLossEvaluator(phys_cfg)
    batch = {
        "atmosphere": torch.zeros(1, 4, 6, 8, 8),
        "terrain": torch.cat([elev, torch.zeros_like(elev), torch.zeros_like(elev)], dim=1),
        "coordinates": coords,
        "valid_mask": torch.ones(1, 4, 1, 8, 8),
    }
    bundle = evaluator(pred, batch, physical_vars={"u": u_windward, "v": v_zero, "q": q, "T": t_k, "P": p_pa})
    assert bundle.available_modules["moisture"] is True
    assert bundle.available_modules["continuity"] is False
