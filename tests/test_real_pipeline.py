"""Unit tests for real-data alignment: 03:00 UTC dates, units, leakage, sea/Kerala masks, and 21ch shapes."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr

from monsoon_pinn.data.cds_imd_loader import (
    align_6h_instantaneous_to_imd_day,
    align_era5_and_imd_by_labels,
    align_hourly_evaporation_to_imd_day,
    compute_dw_dt_from_03utc_tcwv,
    estimate_cds_request_size,
)
from monsoon_pinn.data.dataloader import build_dataloader, monsoon_collate_fn
from monsoon_pinn.data.normalization import ChannelNormalizer, NormalizationError
from monsoon_pinn.data.preprocessing import derive_relative_humidity_from_q_t_p
from monsoon_pinn.data.real_dataset import ATMOSPHERE_CHANNELS_21, RealMonsoonYearDataset
from monsoon_pinn.data.schema import TensorContract, convert_units
from monsoon_pinn.data.spatial_alignment import SpatialGridSpec, build_kerala_mask
from monsoon_pinn.models.pinn_model import build_model
from monsoon_pinn.training.losses import CompositeObjectiveLoss
from monsoon_pinn.utils.config import load_config_bundle


def test_03utc_daily_alignment_dates_and_dwd_t() -> None:
    # Build hourly timestamps from 2018-08-07 00:00 to 2018-08-09 03:00
    t0 = datetime(2018, 8, 7, 0)
    hrs = [np.datetime64(t0 + timedelta(hours=h)) for h in range(52)]
    h, w = 4, 4

    # 6-hourly subset
    hrs_6 = [t for t in hrs if int(str(t)[11:13]) in (0, 6, 12, 18)]
    # Mark D=2018-08-08 window (2018-08-07 06, 12, 18, 2018-08-08 00) with distinct values [10, 20, 30, 40] => mean=25
    vals_6 = np.zeros((len(hrs_6), h, w), dtype=np.float32)
    target_set = {
        np.datetime64("2018-08-07T06:00"),
        np.datetime64("2018-08-07T12:00"),
        np.datetime64("2018-08-07T18:00"),
        np.datetime64("2018-08-08T00:00"),
    }
    counter = 10.0
    for i, t in enumerate(hrs_6):
        if t in target_set:
            vals_6[i] = counter
            counter += 10.0
    da_6 = xr.DataArray(vals_6, dims=("valid_time", "lat", "lon"), coords={"valid_time": hrs_6})
    aligned_6 = align_6h_instantaneous_to_imd_day(da_6, [date(2018, 8, 8)], time_dim="valid_time")
    assert np.allclose(aligned_6[0], 25.0)

    # Hourly evaporation: -0.001 m/hr over (Aug 7 04:00 .. Aug 8 03:00] => 24 mm/day upward => 24/86400 kg m-2 s-1
    vals_1h = np.zeros((len(hrs), h, w), dtype=np.float32)
    evap_start = np.datetime64("2018-08-07T04:00")
    evap_end = np.datetime64("2018-08-08T03:00")
    for i, t in enumerate(hrs):
        if evap_start <= t <= evap_end:
            vals_1h[i] = -0.001
    da_ev = xr.DataArray(vals_1h, dims=("valid_time", "lat", "lon"), coords={"valid_time": hrs})
    aligned_ev = align_hourly_evaporation_to_imd_day(da_ev, [date(2018, 8, 8)], time_dim="valid_time")
    assert np.allclose(aligned_ev[0], 24.0 / 86400.0, rtol=1e-5)

    # dW/dt from 03:00 UTC tcwv: 45.0 on Aug 7 03:00 -> 53.64 on Aug 8 03:00 => +8.64 / 86400 = +1e-4
    hrs_03 = [np.datetime64("2018-08-07T03:00"), np.datetime64("2018-08-08T03:00")]
    vals_w03 = np.stack([np.full((h, w), 45.0, dtype=np.float32), np.full((h, w), 53.64, dtype=np.float32)], axis=0)
    da_w03 = xr.DataArray(vals_w03, dims=("valid_time", "lat", "lon"), coords={"valid_time": hrs_03})
    dw_dt = compute_dw_dt_from_03utc_tcwv(da_w03, [date(2018, 8, 8)], time_dim="valid_time")
    assert np.allclose(dw_dt[0], 1.0e-4, rtol=1e-5)


def test_units_rh_derivation_and_divergence_conversion() -> None:
    # Rain & divergence mm/day -> kg m-2 s-1
    assert np.isclose(convert_units(86.4, "mm/day", "kg m-2 s-1"), 1.0e-3)
    assert np.isclose(convert_units(-43.2, "mm/day", "kg m-2 s-1"), -5.0e-4)

    rh = derive_relative_humidity_from_q_t_p(
        np.array([0.015], dtype=np.float32),
        np.array([295.0], dtype=np.float32),
        np.array([85000.0], dtype=np.float32),
    )
    assert 0.5 < float(rh[0]) < 1.05


def _write_mock_yearly_nc(path: Path, year: int, n_days: int = 10, fill_val: float = 1.0) -> None:
    lats = np.arange(6.5, 15.0 + 1e-6, 0.25, dtype=np.float32)
    lons = np.arange(72.0, 80.0 + 1e-6, 0.25, dtype=np.float32)
    h, w = len(lats), len(lons)
    times = np.array([np.datetime64(f"{year}-06-{d + 1:02d}") for d in range(n_days)])

    # Simulate sea cells (lon < 74.0) as NaN in IMD rainfall
    rain = np.full((n_days, h, w), fill_val * 1e-4, dtype=np.float32)
    rain[:, :, lons < 74.0] = np.nan

    land_mask = np.isfinite(rain).any(axis=0).astype(np.float32)
    kerala_mask = build_kerala_mask(lats, lons, land_mask=land_mask).astype(np.float32)

    data_vars = {"rainfall": (("time", "lat", "lon"), rain)}
    for idx, ch in enumerate(ATMOSPHERE_CHANNELS_21):
        data_vars[ch] = (("time", "lat", "lon"), np.full((n_days, h, w), fill_val + idx * 0.1, dtype=np.float32))
    # Distinct D+1 physical_vars vs past-day inputs to test zero leakage into inputs
    data_vars["evaporation"] = (("time", "lat", "lon"), np.full((n_days, h, w), 9.9e-5, dtype=np.float32))
    data_vars["div_f"] = (("time", "lat", "lon"), np.full((n_days, h, w), -8.8e-5, dtype=np.float32))
    data_vars["dw_dt"] = (("time", "lat", "lon"), np.full((n_days, h, w), 1.1e-5, dtype=np.float32))
    data_vars["elevation"] = (("lat", "lon"), np.full((h, w), 100.0, dtype=np.float32))
    data_vars["slope"] = (("lat", "lon"), np.zeros((h, w), dtype=np.float32))
    data_vars["aspect"] = (("lat", "lon"), np.zeros((h, w), dtype=np.float32))
    data_vars["land_mask"] = (("lat", "lon"), land_mask)
    data_vars["kerala_mask"] = (("lat", "lon"), kerala_mask)

    ds = xr.Dataset(
        data_vars=data_vars,
        coords={"time": times, "lat": lats, "lon": lons},
        attrs={"terrain_source": "era5_surface_geopotential_div_9.80665"},
    )
    ds.to_netcdf(path)


def test_real_dataset_leakage_season_isolation_and_21ch_shapes(tmp_path: Path) -> None:
    cfg = load_config_bundle("configs")
    grid = SpatialGridSpec.from_config(cfg.data)
    assert (grid.height, grid.width) == (35, 33)

    _write_mock_yearly_nc(tmp_path / "monsoon_2014.nc", 2014, n_days=9, fill_val=2.0)
    _write_mock_yearly_nc(tmp_path / "monsoon_2015.nc", 2015, n_days=9, fill_val=5.0)

    train_ds = RealMonsoonYearDataset(cfg.data, cache_dir=tmp_path, split="train", years_override=[2014])
    val_ds = RealMonsoonYearDataset(
        cfg.data,
        cache_dir=tmp_path,
        split="val",
        normalizer=train_ds.normalizer,
        terrain_normalizer=train_ds.terrain_normalizer,
        years_override=[2015],
    )
    # 9 days with T=7, T_out=1 -> 2 windows per year; never crosses 2014 -> 2015
    assert len(train_ds) == 2
    assert len(val_ds) == 2
    assert train_ds.normalizer.fitted_on_split == "train"

    with pytest.raises(NormalizationError):
        ChannelNormalizer().fit(np.ones((2, 21, 35, 33)), channel_axis=1, split_name="val")

    loader = build_dataloader(train_ds, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    TensorContract.validate_batch(batch, t_in=7, t_out=1, c_atm=21, c_terrain=3)

    assert batch["atmosphere"].shape == (2, 7, 21, 35, 33)
    assert batch["target"].shape == (2, 1, 1, 35, 33)
    assert batch["target_mask"].shape == (2, 1, 1, 35, 33)
    assert batch["kerala_mask"].shape == (2, 1, 1, 35, 33)
    # Sea cells (target_mask == 0) must not crash collate even if raw IMD had NaNs
    assert batch["target_mask"].sum() > 0
    assert batch["kerala_mask"].sum() > 0
    assert batch["kerala_mask"].sum() < batch["target_mask"].sum()
    assert set(batch["physical_vars"].keys()) == {"E", "div_f", "dw_dt"}

    # Verify 21ch MonsoonPINN + CompositeObjectiveLoss with continuity/thermo disabled & orographic weight=0
    model = build_model(cfg.model, input_steps=7)
    out = model(batch)
    assert out["prediction"].shape == (2, 1, 1, 35, 33)
    obj = CompositeObjectiveLoss(cfg.physics, cfg.training)
    res = obj(out, batch, model=model, physics_enabled=True)
    assert res["availability"]["continuity"] is False
    assert res["availability"]["thermodynamic"] is False
    assert res["availability"]["moisture"] is True
    assert res["weights"]["orographic"] == 0.0
    assert torch.isfinite(res["total_loss"])
    res["total_loss"].backward()


def test_cds_size_estimator() -> None:
    est = estimate_cds_request_size(date(2018, 8, 8), date(2018, 8, 16))
    assert est.calendar_days == 10
    assert est.grid_points == 35 * 33
    assert est.total_era5_mb < 10.0


def test_era5_descending_imd_ascending_label_alignment() -> None:
    """Verify ERA5 (15.0 -> 6.5) and IMD (6.5 -> 15.0) align strictly by coordinate labels."""
    lats_desc = np.arange(15.0, 6.5 - 1e-6, -0.25, dtype=np.float32)
    lats_asc = np.arange(6.5, 15.0 + 1e-6, 0.25, dtype=np.float32)
    lons = np.arange(72.0, 80.0 + 1e-6, 0.25, dtype=np.float32)

    lat_d, lon_d = np.meshgrid(lats_desc, lons, indexing="ij")
    lat_a, lon_a = np.meshgrid(lats_asc, lons, indexing="ij")

    era5_da = xr.DataArray(
        (lat_d * 100.0 + lon_d).astype(np.float32),
        dims=("latitude", "longitude"),
        coords={"latitude": lats_desc, "longitude": lons},
    )
    imd_da = xr.DataArray(
        (lat_a * 100.0 + lon_a).astype(np.float32),
        dims=("lat", "lon"),
        coords={"lat": lats_asc, "lon": lons},
    )

    e_aligned, i_aligned = align_era5_and_imd_by_labels(era5_da, imd_da)
    assert np.allclose(e_aligned["lat"].values, lats_asc)
    assert np.allclose(i_aligned["lat"].values, lats_asc)
    assert np.allclose(e_aligned.values, i_aligned.values, atol=1e-4)
    # Explicitly verify southern edge (6.5 N) and northern edge (15.0 N) were not inverted
    assert np.isclose(float(e_aligned.sel(lat=6.5, lon=72.0).values), 650.0 + 72.0)
    assert np.isclose(float(e_aligned.sel(lat=15.0, lon=80.0).values), 1500.0 + 80.0)


def test_evaporation_not_zero_filled_or_interpolated() -> None:
    """Missing hourly evaporation cell must remain NaN rather than being zero-filled."""
    t0 = datetime(2018, 8, 7, 4)
    hrs = [np.datetime64(t0 + timedelta(hours=h)) for h in range(24)]
    vals = np.full((24, 3, 3), -0.001, dtype=np.float32)
    vals[5, 1, 1] = np.nan
    da = xr.DataArray(vals, dims=("valid_time", "lat", "lon"), coords={"valid_time": hrs})
    aligned = align_hourly_evaporation_to_imd_day(da, [date(2018, 8, 8)], time_dim="valid_time")
    assert np.isnan(aligned[0, 1, 1])
    assert np.isclose(aligned[0, 0, 0], 24.0 / 86400.0, rtol=1e-5)
