"""Phase 1 benchmark & comparison: Earthmover ERA5 Icechunk vs cached CDS files (2018-08-07..16)."""

from __future__ import annotations

import time
from pathlib import Path

import cdsapi
import icechunk
import numpy as np
import xarray as xr


def open_earthmover_era5() -> icechunk.Session:
    cfg = icechunk.RepositoryConfig(
        max_concurrent_requests=4,
        storage=icechunk.StorageSettings(
            timeouts=icechunk.StorageTimeoutSettings(
                connect_timeout_ms=30000,
                read_timeout_ms=180000,
                operation_timeout_ms=300000,
            ),
            retries=icechunk.StorageRetriesSettings(max_tries=8, initial_backoff_ms=500, max_backoff_ms=10000),
        ),
        manifest=icechunk.ManifestConfig(
            preload=icechunk.ManifestPreloadConfig(preload_if=icechunk.ManifestPreloadCondition.false())
        ),
    )
    storage = icechunk.s3_storage(
        bucket="earthmover-icechunk-era5",
        prefix="icechunkV2",
        region="us-east-1",
        anonymous=True,
    )
    repo = icechunk.Repository.open(storage, config=cfg)
    return repo.readonly_session("main")


def report_diff(name: str, em_arr: np.ndarray, cds_arr: np.ndarray, em_unit: str, cds_unit: str) -> float:
    diff = np.abs(em_arr.astype(np.float64) - cds_arr.astype(np.float64))
    max_abs = float(np.nanmax(diff))
    mean_abs = float(np.nanmean(diff))
    scale = max(float(np.nanmax(np.abs(cds_arr))), 1e-12)
    rel = max_abs / scale
    print(
        f"  {name:10s} | EM unit={em_unit:16s} CDS unit={cds_unit:22s} | "
        f"max|diff|={max_abs:.4e} mean|diff|={mean_abs:.4e} rel={rel:.4e}",
        flush=True,
    )
    return max_abs


def main() -> int:
    # 0. Check CDS job 97e7439b without cancelling or resubmitting
    c = cdsapi.Client()
    r = c.client.get_remote("97e7439b-88e3-40d2-af9f-a16ea9e0fd5e")
    print(f"CDS job 97e7439b-88e3-40d2-af9f-a16ea9e0fd5e status: {r.status}", flush=True)
    cds_tcwv03_path = Path("data/raw/era5_cds/era5_tcwv_03utc_2018-08-08_2018-08-16.nc")
    if str(r.status).lower() == "successful" and not cds_tcwv03_path.exists():
        print("CDS tcwv@03:00 arrived! Downloading for comparison...", flush=True)
        r.download(str(cds_tcwv03_path))

    t_open0 = time.perf_counter()
    session = open_earthmover_era5()
    ds_single_sp = xr.open_zarr(session.store, group="single/spatial", consolidated=False, chunks=None)
    t_open_s = time.perf_counter() - t_open0
    print(f"\nEarthmover single/spatial open time: {t_open_s:.2f}s", flush=True)

    expected_single = ["sp", "tcwv", "viwve", "viwvn", "vimdf", "e", "total_evaporation", "z"]
    present_single = [v for v in expected_single if v in ds_single_sp.data_vars]
    missing_single = [v for v in expected_single if v not in ds_single_sp.data_vars]
    print("Earthmover single/spatial present from checklist:", present_single, flush=True)
    print("Earthmover single/spatial MISSING from checklist:", missing_single, flush=True)
    print("  (Earthmover has 'ie' [instantaneous moisture flux] and 'slhf' [latent heat flux] instead of 'e'/'total_evaporation')", flush=True)

    sample_ts = np.array([np.datetime64("2018-08-08T12:00:00")])

    # 1. Single-level comparison (sp, tcwv, ie, slhf)
    t0 = time.perf_counter()
    em_sl = (
        ds_single_sp[["sp", "tcwv", "ie", "slhf"]]
        .sel(valid_time=sample_ts, latitude=slice(15.0, 6.5), longitude=slice(72.0, 80.0))
        .compute()
    )
    t_sl = time.perf_counter() - t0
    print(f"\nsingle/spatial (sp, tcwv, ie, slhf @ 1 step): {t_sl:.2f}s | shape={em_sl['tcwv'].shape}", flush=True)

    with (
        xr.open_dataset("data/raw/era5_cds/era5_sl_6h_2018-08-08_2018-08-16.nc") as cds_sl,
        xr.open_dataset("data/raw/era5_cds/era5_evap_1h_2018-08-08_2018-08-16.nc") as cds_ev,
    ):
        print("\n=== Single-Level Comparison (2018-08-08T12:00) ===", flush=True)
        for v in ["sp", "tcwv"]:
            cds_sub = cds_sl[v].sel(valid_time=sample_ts).sortby("latitude")
            a_em, a_cds = xr.align(em_sl[v].sortby("latitude"), cds_sub, join="exact")
            report_diff(v, a_em.values, a_cds.values, em_sl[v].attrs.get("units", ""), cds_sl[v].attrs.get("units", ""))

        cds_e_var = "e" if "e" in cds_ev else "total_evaporation"
        cds_ev_sub = cds_ev[cds_e_var].sel(valid_time=sample_ts).sortby("latitude")
        a_ie, a_e = xr.align(em_sl["ie"].sortby("latitude"), cds_ev_sub, join="exact")
        cds_e_rate = a_e.values * 1000.0 / 3600.0
        print(
            f"  ie vs e/3600 (sign check): EM ie min/mean/max=({float(a_ie.min()):.3e}, {float(a_ie.mean()):.3e}, {float(a_ie.max()):.3e}) | "
            f"CDS e_rate min/mean/max=({float(cds_e_rate.min()):.3e}, {float(cds_e_rate.mean()):.3e}, {float(cds_e_rate.max()):.3e})",
            flush=True,
        )
        report_diff("ie vs e*", a_ie.values, cds_e_rate, "kg m**-2 s**-1", "m/hr * 1000/3600")

        a_slhf, _ = xr.align(em_sl["slhf"].sortby("latitude"), cds_ev_sub, join="exact")
        slhf_rate = a_slhf.values / (2.501e6 * 3600.0)
        report_diff("slhf/Lv", slhf_rate, cds_e_rate, "J m-2 / (Lv*3600)", "m/hr * 1000/3600")
        print(
            f"  CDS-only variables (missing in Earthmover): viwve={cds_sl['viwve'].attrs.get('units')}, "
            f"viwvn={cds_sl['viwvn'].attrs.get('units')}, vimdf={cds_sl['vimdf'].attrs.get('units')}, "
            f"z={cds_sl['z'].attrs.get('units')}",
            flush=True,
        )

    # 2. Pressure-level comparison (u, v, q, t)
    t_open_p0 = time.perf_counter()
    ds_press_sp = xr.open_zarr(session.store, group="pressure/spatial", consolidated=False, chunks=None)
    t_open_p = time.perf_counter() - t_open_p0
    print(f"\nEarthmover pressure/spatial open time: {t_open_p:.2f}s", flush=True)
    print("Earthmover pressure levels:", ds_press_sp.pressure_level.values.tolist(), flush=True)

    t1 = time.perf_counter()
    em_pl = (
        ds_press_sp[["u", "v", "q", "t"]]
        .sel(
            valid_time=sample_ts,
            pressure_level=[850, 700, 500],
            latitude=slice(15.0, 6.5),
            longitude=slice(72.0, 80.0),
        )
        .compute()
    )
    t_pl = time.perf_counter() - t1
    print(f"pressure/spatial (u,v,q,t x 3 lvls @ 1 step): {t_pl:.2f}s | shape={em_pl['u'].shape}", flush=True)

    with xr.open_dataset("data/raw/era5_cds/era5_pl_6h_2018-08-08_2018-08-16.nc") as cds_pl:
        print("\n=== Pressure-Level Comparison (2018-08-08T12:00) ===", flush=True)
        for v in ["u", "v", "q", "t"]:
            cds_sub = cds_pl[v].sel(valid_time=sample_ts).sortby("latitude")
            a_em, a_cds = xr.align(em_pl[v].sortby("latitude"), cds_sub, join="exact")
            report_diff(v, a_em.values, a_cds.values, em_pl[v].attrs.get("units", ""), cds_pl[v].attrs.get("units", ""))

    em_tcwv03_path = Path("data/raw/era5_earthmover/era5_tcwv_03utc_2018-08-07_2018-08-16.nc")
    if cds_tcwv03_path.exists() and em_tcwv03_path.exists():
        with xr.open_dataset(cds_tcwv03_path) as cds_w03, xr.open_dataset(em_tcwv03_path) as em_w03:
            v_w = "tcwv" if "tcwv" in cds_w03 else list(cds_w03.data_vars)[0]
            a_em03, a_cds03 = xr.align(em_w03["tcwv"].sortby("latitude"), cds_w03[v_w].sortby("latitude"), join="exact")
            report_diff("tcwv@03", a_em03.values, a_cds03.values, "kg m**-2", cds_w03[v_w].attrs.get("units", ""))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
