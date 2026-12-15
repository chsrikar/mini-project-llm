"""MONSOON-PINN master CLI entrypoint for no-data inspection, validation, and testing."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow running directly from repository root without editable install
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import torch

from monsoon_pinn.data.dataloader import inspect_data_sources
from monsoon_pinn.data.schema import TensorContract, describe_expected_schema
from monsoon_pinn.data.spatial_alignment import SpatialGridSpec
from monsoon_pinn.models.pinn_model import build_model
from monsoon_pinn.physics.continuity import AtmosphericContinuityPhysics
from monsoon_pinn.physics.moisture_transport import (
    compute_grid_spacing_tensors,
    spatial_gradient_2d,
)
from monsoon_pinn.physics.thermodynamics import ThermodynamicsPhysics
from monsoon_pinn.training.losses import CompositeObjectiveLoss
from monsoon_pinn.utils.config import load_config_bundle
from monsoon_pinn.utils.device import get_device_info
from monsoon_pinn.utils.logging import setup_logging


def run_inspect(config_dir: str) -> int:
    """Inspect configuration, model architecture, expected schemas, dataset availability, and device."""
    cfg = load_config_bundle(config_dir)
    device_info = get_device_info(str(cfg.training.get("device", "auto")))
    grid = SpatialGridSpec.from_config(cfg.data)

    t_in = int(cfg.data["temporal"]["input_steps"])
    model = build_model(cfg.model, input_steps=t_in)
    param_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("=== MONSOON-PINN: System Inspection (No-Data Mode) ===")
    print(f"\n[1] Compute Device:")
    print(f"  selected       : {device_info.selected}")
    print(f"  torch_version  : {device_info.torch_version}")
    print(f"  cuda_available : {device_info.cuda_available} ({device_info.cuda_device_name})")
    print(f"  mps_available  : {device_info.mps_available}")

    print(f"\n[2] Geographic Grid Configuration:")
    print(f"  region         : {cfg.data['region']['name']} ({grid.crs})")
    print(f"  bounding_box   : lat=[{grid.lat_min}, {grid.lat_max}], lon=[{grid.lon_min}, {grid.lon_max}]")
    print(f"  grid_shape     : H={grid.height}, W={grid.width} (configurable; dy_deg={grid.dy_deg}, dx_deg={grid.dx_deg})")
    print(f"  temporal       : freq={cfg.data['temporal']['frequency']}, T_in={t_in}, T_out={cfg.data['temporal']['forecast_horizon']}")

    print(f"\n[3] Model Architecture:")
    print(f"  model_type     : {cfg.model['architecture']['model_type']}")
    print(f"  temporal_enc   : {cfg.model['temporal_encoder']['type']}")
    print(f"  fusion_method  : {cfg.model['feature_fusion']['method']}")
    print(f"  terrain_branch : enabled={cfg.model['terrain_encoder']['enabled']}")
    print(f"  probabilistic  : {cfg.model['prediction_head']['probabilistic']}")
    print(f"  parameters     : {param_count:,} total / {trainable_count:,} trainable")

    print(f"\n[4] Expected Tensor Contract & Variable Schemas:")
    print(json.dumps(describe_expected_schema(), indent=2))

    print(f"\n[5] Dataset Source Availability:")
    availability = inspect_data_sources(cfg.data)
    missing_count = 0
    for name, status in availability.items():
        flag = "READY" if (status.enabled and status.exists_on_disk) else "MISSING/UNCONFIGURED"
        if flag != "READY":
            missing_count += 1
        print(f"  - {name:16s} [{flag}]: {status.status_message}")

    print(
        f"\nSummary: {len(availability) - missing_count}/{len(availability)} data sources ready. "
        "Training remains blocked until real target observations are connected."
    )
    return 0


def run_validate(config_dir: str) -> int:
    """Validate configs, module interfaces, physics math checks, and shape-only model I/O."""
    cfg = load_config_bundle(config_dir)
    grid = SpatialGridSpec.from_config(cfg.data)
    t_in = int(cfg.data["temporal"]["input_steps"])
    t_out = int(cfg.data["temporal"]["forecast_horizon"])
    c_atm = int(cfg.model["architecture"]["in_atmosphere_channels"])
    c_ter = int(cfg.model["architecture"]["in_terrain_channels"])

    print("=== MONSOON-PINN: Structural & Mathematical Validation ===")
    print("[1/5] Configurations validated successfully.")

    # [2/5] Validate all model variants with explicit shape-only structural tensors
    coords_np = grid.build_coordinate_tensor()
    b = 2
    shape_only_batch = {
        "atmosphere": torch.zeros(b, t_in, c_atm, grid.height, grid.width, dtype=torch.float32),
        "terrain": torch.zeros(b, c_ter, grid.height, grid.width, dtype=torch.float32),
        "rainfall_history": torch.zeros(b, t_in, 1, grid.height, grid.width, dtype=torch.float32),
        "target": torch.zeros(b, t_out, 1, grid.height, grid.width, dtype=torch.float32),
        "coordinates": torch.from_numpy(coords_np).unsqueeze(0).expand(b, -1, -1, -1).clone(),
        "valid_mask": torch.ones(b, t_in, 1, grid.height, grid.width, dtype=torch.float32),
        "time": [{"note": "shape_only_structural_validation"} for _ in range(b)],
        "metadata": [{"is_real_observation": False} for _ in range(b)],
    }
    TensorContract.validate_batch(shape_only_batch, t_in=t_in, t_out=t_out, c_atm=c_atm, c_terrain=c_ter)

    for mtype in ("baseline_cnn", "baseline_lstm", "baseline_conv_lstm", "monsoon_pinn"):
        m_cfg = {**cfg.model, "architecture": {**cfg.model["architecture"], "model_type": mtype}}
        model = build_model(m_cfg, input_steps=t_in)
        out = model(shape_only_batch)
        pred = out["prediction"]
        assert pred.shape == (b, t_out, 1, grid.height, grid.width), f"{mtype} shape mismatch: {pred.shape}"
        assert torch.all(pred >= 0.0), f"{mtype} produced negative rainfall!"
    print("[2/5] Model interfaces & nonnegative output shapes validated (E1-E6 variants).")

    # [3/5] Physics mathematical unit checks
    coords = shape_only_batch["coordinates"]
    dx_m, dy_m = compute_grid_spacing_tensors(coords, coordinate_mode="spherical")
    assert torch.all(dx_m > 0) and torch.all(dy_m > 0)

    # Linear field derivative check in projected mode: f(x, y) = 2x + 3y => df/dx=2, df/dy=3
    y_m = torch.arange(grid.height, dtype=torch.float32).view(1, 1, -1, 1).expand(1, 1, grid.height, grid.width) * 1000.0
    x_m = torch.arange(grid.width, dtype=torch.float32).view(1, 1, 1, -1).expand(1, 1, grid.height, grid.width) * 1000.0
    proj_coords = torch.cat([y_m, x_m], dim=1)
    dx_p, dy_p = compute_grid_spacing_tensors(proj_coords, coordinate_mode="projected")
    f_lin = 2.0 * x_m + 3.0 * y_m
    df_dx, df_dy = spatial_gradient_2d(f_lin, dx_p, dy_p)
    assert torch.allclose(df_dx, torch.full_like(df_dx, 2.0), atol=1e-4)
    assert torch.allclose(df_dy, torch.full_like(df_dy, 3.0), atol=1e-4)

    # Thermodynamic saturation vapor pressure at 300 K (~3536 Pa under Bolton 1980)
    thermo = ThermodynamicsPhysics(cfg.physics)
    es_300 = thermo.saturation_vapor_pressure_pa(torch.tensor([300.0]))
    assert 3400.0 < float(es_300.item()) < 3700.0

    # Continuity must report unavailable if omega is absent
    cont = AtmosphericContinuityPhysics(cfg.physics)
    cont_out = cont(coordinates=coords, u=torch.zeros(b, 1, grid.height, grid.width), v=torch.zeros(b, 1, grid.height, grid.width))
    assert cont_out.available is False
    print("[3/5] Physics mathematical operators and unavailability guards validated.")

    # [4/5] Composite objective & gradient check
    pinn = build_model(cfg.model, input_steps=t_in)
    obj = CompositeObjectiveLoss(cfg.physics, cfg.training)
    out = pinn(shape_only_batch)
    # Provide valid SI temperature/pressure for thermo check
    pvars = {
        "T": torch.full((b, 1, grid.height, grid.width), 300.0),
        "P": torch.full((b, 1, grid.height, grid.width), 100000.0),
        "q": torch.full((b, 1, grid.height, grid.width), 0.015),
    }
    loss_dict = obj(out, shape_only_batch, model=pinn, physical_vars=pvars, physics_enabled=True)
    loss_dict["total_loss"].backward()
    has_grad = any(p.grad is not None and torch.isfinite(p.grad).all() for p in pinn.parameters())
    assert has_grad, "No finite gradients propagated through CompositeObjectiveLoss!"
    print("[4/5] Composite loss and differentiability validated.")

    # [5/5] Separate dataset availability report
    print("[5/5] Real dataset availability check (reported separately):")
    for name, status in inspect_data_sources(cfg.data).items():
        state = "READY" if (status.enabled and status.exists_on_disk) else "MISSING"
        print(f"  - {name:16s} [{state}]: {status.status_message}")

    print("\nValidation PASSED (structural & mathematical checks only; no real datasets connected).")
    return 0


def run_tests(pytest_args: list[str]) -> int:
    """Execute pytest test suite."""
    import pytest

    args = pytest_args if pytest_args else ["tests"]
    return int(pytest.main(args))


def main() -> int:
    parser = argparse.ArgumentParser(description="MONSOON-PINN Framework CLI")
    parser.add_argument(
        "--mode",
        choices=["inspect", "validate", "test"],
        required=True,
        help="Execution mode: inspect | validate | test",
    )
    parser.add_argument("--config-dir", default="configs", help="Path to YAML config directory.")
    parser.add_argument("extra", nargs="*", help="Extra arguments forwarded to pytest in test mode.")
    args = parser.parse_args()

    setup_logging()
    if args.mode == "inspect":
        return run_inspect(args.config_dir)
    if args.mode == "validate":
        return run_validate(args.config_dir)
    return run_tests(args.extra)


if __name__ == "__main__":
    raise SystemExit(main())
