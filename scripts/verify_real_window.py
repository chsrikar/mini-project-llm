"""Verification Steps 2-4 on real downloaded window (2018-08-08 to 2018-08-16).

Step 2: Download 2018-08-08 to 2018-08-16 (after printing CDS request size) and print shapes & value ranges.
Step 3: Compute the moisture-budget residual using OBSERVED rain and report its size.
Step 4: Run one forward and backward pass with finite losses and gradients, then stop.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import torch
import xarray as xr

from monsoon_pinn.data.cds_imd_loader import MissingCDSCredentialsError, build_yearly_cache_file
from monsoon_pinn.data.dataloader import build_dataloader
from monsoon_pinn.data.real_dataset import ATMOSPHERE_CHANNELS_21, RealMonsoonYearDataset
from monsoon_pinn.models.pinn_model import build_model
from monsoon_pinn.physics.moisture_transport import MoistureTransportPhysics
from monsoon_pinn.training.losses import CompositeObjectiveLoss
from monsoon_pinn.utils.config import load_config_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify real IMD + CDS ERA5 window (Steps 2-4).")
    parser.add_argument("--start-date", default="2018-08-08")
    parser.add_argument("--end-date", default="2018-08-16")
    parser.add_argument("--cache-dir", default="data/processed/verify_2018")
    parser.add_argument("--raw-dir", default="data/raw")
    parser.add_argument("--srtm-path", default=None)
    parser.add_argument("--tcwv03-override", default=None, help="Optional cached tcwv@03:00 NetCDF path.")
    parser.add_argument("--tcwv03-source", default="cds", help="Provenance label for tcwv@03:00 source.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite cached yearly NetCDF.")
    parser.add_argument("--overfit-steps", type=int, default=80, help="Phase 0 intentional overfit steps (0 to skip).")
    parser.add_argument("--overfit-lr", type=float, default=3e-3, help="Learning rate for intentional 9-day overfit check.")
    args = parser.parse_args()

    s_date = date.fromisoformat(args.start_date)
    e_date = date.fromisoformat(args.end_date)
    cfg = load_config_bundle("configs")

    print(f"=== Step 2: Download & Align {s_date} to {e_date} ===")
    try:
        nc_path = build_yearly_cache_file(
            year=s_date.year,
            out_dir=args.cache_dir,
            raw_dir=args.raw_dir,
            start_date=s_date,
            end_date=e_date,
            srtm_path=args.srtm_path,
            overwrite=args.overwrite,
            tcwv03_override_path=args.tcwv03_override,
            tcwv03_source_label=args.tcwv03_source,
        )
    except MissingCDSCredentialsError as exc:
        print(f"BLOCKED (missing CDS credentials): {exc}", file=sys.stderr)
        return 2

    with xr.open_dataset(nc_path) as ds:
        print(
            f"\nCached file: {nc_path} "
            f"(terrain_source={ds.attrs.get('terrain_source')}, tcwv03_source={ds.attrs.get('tcwv03_source')})"
        )
        print("Shapes & Value Ranges:")
        for v in ["rainfall", *ATMOSPHERE_CHANNELS_21, "evaporation", "div_f", "dw_dt", "elevation", "land_mask", "kerala_mask"]:
            arr = ds[v].values
            finite = arr[np.isfinite(arr)]
            if finite.size > 0:
                print(
                    f"  {v:14s} shape={str(arr.shape):16s} "
                    f"min={finite.min():.4e} mean={finite.mean():.4e} max={finite.max():.4e} "
                    f"({ds[v].attrs.get('units', '')})"
                )
            else:
                print(f"  {v:14s} shape={str(arr.shape):16s} ALL NaN")

        print("\n=== Step 3: Moisture-Budget Residual Using OBSERVED Rain ===")
        # Evaluate R_m = dW/dt + div(F) - E + P_obs over valid IMD land cells and Kerala cells
        p_obs = torch.from_numpy(np.nan_to_num(ds["rainfall"].values, nan=0.0)).unsqueeze(1)  # [N, 1, H, W]
        p_obs_5d = p_obs.unsqueeze(1)  # [B=N, T_out=1, 1, H, W]
        land = torch.from_numpy(np.isfinite(ds["rainfall"].values).astype(np.float32)).unsqueeze(1).unsqueeze(2)
        kerala = torch.from_numpy((ds["kerala_mask"].values[None, :, :] * np.isfinite(ds["rainfall"].values)).astype(np.float32)).unsqueeze(1).unsqueeze(2)

        lats = ds["lat"].values.astype(np.float32)
        lons = ds["lon"].values.astype(np.float32)
        lat_2d, lon_2d = np.meshgrid(lats, lons, indexing="ij")
        coords = torch.from_numpy(np.stack([lat_2d, lon_2d], axis=0)).unsqueeze(0).expand(p_obs.shape[0], -1, -1, -1)

        mt = MoistureTransportPhysics(cfg.physics)
        e_t = torch.from_numpy(ds["evaporation"].values).unsqueeze(1)
        div_t = torch.from_numpy(ds["div_f"].values).unsqueeze(1)
        dw_t = torch.from_numpy(ds["dw_dt"].values).unsqueeze(1)

        res_land = mt(
            prediction=p_obs_5d,
            coordinates=coords,
            evaporation=e_t,
            moisture_flux_divergence=div_t,
            dw_dt=dw_t,
            valid_mask=land,
        )
        res_kerala = mt(
            prediction=p_obs_5d,
            coordinates=coords,
            evaporation=e_t,
            moisture_flux_divergence=div_t,
            dw_dt=dw_t,
            valid_mask=kerala,
        )
        obs_land_mm = float((p_obs_5d * land).sum().item() / max(float(land.sum().item()), 1.0) * 86400.0)
        obs_ker_mm = float((p_obs_5d * kerala).sum().item() / max(float(kerala.sum().item()), 1.0) * 86400.0)
        land_res_mm = res_land.diagnostics["mean_abs_residual_kg_m2_s"] * 86400.0
        ker_res_mm = res_kerala.diagnostics["mean_abs_residual_kg_m2_s"] * 86400.0
        print(f"  Observed rain mean (IMD land): {obs_land_mm:.2f} mm/day | |R_m| mean: {land_res_mm:.2f} mm/day (loss={res_land.loss.item():.4f})")
        print(f"  Observed rain mean (Kerala):   {obs_ker_mm:.2f} mm/day | |R_m| mean: {ker_res_mm:.2f} mm/day (loss={res_kerala.loss.item():.4f})")

    print("\n=== Step 4: One Forward + Backward Pass ===")
    ds_real = RealMonsoonYearDataset(cfg.data, cache_dir=args.cache_dir, split="train", years_override=[s_date.year])
    loader = build_dataloader(ds_real, batch_size=len(ds_real), shuffle=False)
    batch = next(iter(loader))

    model = build_model(cfg.model, input_steps=int(cfg.data["temporal"]["input_steps"]))
    obj = CompositeObjectiveLoss(cfg.physics, cfg.training)
    model.train()
    model.zero_grad(set_to_none=True)

    outputs = model(batch)
    res = obj(outputs, batch, model=model, physics_enabled=True)
    total_loss = res["total_loss"]
    assert torch.isfinite(total_loss), f"Non-finite total_loss: {total_loss}"
    total_loss.backward()

    grad_norms = [float(p.grad.detach().norm().item()) for p in model.parameters() if p.grad is not None]
    assert grad_norms and all(np.isfinite(g) for g in grad_norms), "Non-finite or missing gradients!"
    print(f"  batch_size     : {batch['atmosphere'].shape[0]}")
    print(f"  prediction     : {tuple(outputs['prediction'].shape)}, min={outputs['prediction'].min().item():.4e}, max={outputs['prediction'].max().item():.4e}")
    print(f"  total_loss     : {total_loss.item():.6f}")
    for k, v in res["losses"].items():
        print(f"  loss/{k:13s}: {v.item():.6f} (available={res['availability'][k]}, weight={res['weights'][k]})")
    print(f"  grad_norm_mean : {np.mean(grad_norms):.6f}, max={np.max(grad_norms):.6f}")

    if args.overfit_steps > 0:
        print(f"\n=== Phase 0 Overfit Check ({args.overfit_steps} steps on 9-day window, weights discarded) ===")
        # Intentional overfit on the 2-sample batch using supervised data loss to confirm pipeline optimization
        overfit_model = build_model(cfg.model, input_steps=int(cfg.data["temporal"]["input_steps"]))
        overfit_model.train()
        opt = torch.optim.AdamW(overfit_model.parameters(), lr=args.overfit_lr, weight_decay=0.0)
        initial_data_loss = None
        final_data_loss = None
        for step in range(1, args.overfit_steps + 1):
            opt.zero_grad(set_to_none=True)
            out_step = overfit_model(batch)
            res_step = obj(out_step, batch, model=overfit_model, physics_enabled=False)
            loss_step = res_step["losses"]["data"]
            if initial_data_loss is None:
                initial_data_loss = float(loss_step.detach().item())
            loss_step.backward()
            torch.nn.utils.clip_grad_norm_(overfit_model.parameters(), 1.0)
            opt.step()
            final_data_loss = float(loss_step.detach().item())
            if step in (1, 10, 25, 50, args.overfit_steps):
                print(f"  step {step:3d}/{args.overfit_steps}: data_loss={final_data_loss:.6f}")
        del overfit_model, opt
        print(f"  Overfit complete (weights discarded): initial_data_loss={initial_data_loss:.6f} -> final_data_loss={final_data_loss:.6f}")

    print("\nVerification Steps 2-4 PASSED. Stopping before full training as requested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
