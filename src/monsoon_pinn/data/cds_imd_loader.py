"""CDS API (ERA5) and IMD gridded rainfall loader with daily 03:00 UTC alignment.

Implements:
- Request size estimation prior to CDS API download.
- Pressure-level 6-hourly (00, 06, 12, 18 UTC) downloads at 850/700/500 hPa.
- Single-level 6-hourly instantaneous fields (sp, tcwv, viwve, viwvn, divergence) + static z.
- Single-level hourly evaporation summed over exact IMD day (D-1 03:00 UTC, D 03:00 UTC].
- tcwv at 03:00 UTC for exact dW/dt = (tcwv(D 03:00) - tcwv(D-1 03:00)) / 86400.
- Optional SRTM DEM terrain or fallback to ERA5 surface geopotential / 9.80665.
- Credential reading strictly from ~/.cdsapirc (or CDSAPI_RC) via cdsapi.Client(), never logged.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from monsoon_pinn.data.preprocessing import (
    compute_terrain_slope_aspect,
    derive_relative_humidity_from_q_t_p,
)
from monsoon_pinn.data.schema import convert_units
from monsoon_pinn.data.spatial_alignment import build_kerala_mask


ERA5_AREA_NWSE = [15.0, 72.0, 6.5, 80.0]  # North, West, South, East
ERA5_GRID_RES = [0.25, 0.25]
ERA5_PRESSURE_LEVELS_HPA = [850, 700, 500]
GRAVITY_MS2 = 9.80665


class MissingCDSCredentialsError(RuntimeError):
    """Raised when ~/.cdsapirc (or CDSAPI_RC) is absent before a CDS API download."""


@dataclass(frozen=True)
class RequestSizeEstimate:
    """Estimated uncompressed transfer/storage footprint for a CDS ERA5 request."""

    start_date: str
    end_date: str
    calendar_days: int
    grid_points: int
    pressure_level_mb: float
    single_level_6h_mb: float
    evaporation_hourly_mb: float
    tcwv_03utc_mb: float
    total_era5_mb: float

    def summary_text(self) -> str:
        return (
            f"CDS ERA5 Estimated Request Size ({self.start_date} to {self.end_date}, "
            f"{self.calendar_days} calendar days, grid={self.grid_points} pts [35x33]):\n"
            f"  - Pressure-level 6h (u, v, q, T @ 850/700/500 hPa): {self.pressure_level_mb:.2f} MB\n"
            f"  - Single-level 6h (sp, tcwv, viwve, viwvn, div_f):  {self.single_level_6h_mb:.2f} MB\n"
            f"  - Hourly evaporation (24h/day):                     {self.evaporation_hourly_mb:.2f} MB\n"
            f"  - Instantaneous tcwv @ 03:00 UTC (for dW/dt):       {self.tcwv_03utc_mb:.2f} MB\n"
            f"  - Total uncompressed ERA5 payload:                  {self.total_era5_mb:.2f} MB"
        )


def estimate_cds_request_size(
    start_date: date,
    end_date: date,
    lat_count: int = 35,
    lon_count: int = 33,
    n_levels: int = 3,
) -> RequestSizeEstimate:
    """Estimate uncompressed float32 CDS request size before downloading."""
    # Need D-1 03:00/04:00 UTC to align IMD day D = start_date
    cal_days = max(1, (end_date - start_date).days + 2)
    pts = lat_count * lon_count
    bytes_per_field = pts * 4

    pl_mb = (4 * n_levels * cal_days * 4 * bytes_per_field) / (1024.0 ** 2)
    sl_6h_mb = (5 * cal_days * 4 * bytes_per_field) / (1024.0 ** 2)
    evap_1h_mb = (1 * cal_days * 24 * bytes_per_field) / (1024.0 ** 2)
    tcwv_03_mb = (1 * cal_days * 1 * bytes_per_field) / (1024.0 ** 2)
    total = pl_mb + sl_6h_mb + evap_1h_mb + tcwv_03_mb

    return RequestSizeEstimate(
        start_date=start_date.isoformat(),
        end_date=end_date.isoformat(),
        calendar_days=cal_days,
        grid_points=pts,
        pressure_level_mb=pl_mb,
        single_level_6h_mb=sl_6h_mb,
        evaporation_hourly_mb=evap_1h_mb,
        tcwv_03utc_mb=tcwv_03_mb,
        total_era5_mb=total,
    )


def ensure_cds_credentials() -> Path:
    """Verify ~/.cdsapirc or CDSAPI_RC exists without ever reading/printing secret contents."""
    env_rc = os.environ.get("CDSAPI_RC")
    rc_path = Path(env_rc).expanduser() if env_rc else (Path.home() / ".cdsapirc")
    if not rc_path.exists():
        raise MissingCDSCredentialsError(
            f"CDS API credentials file not found at '{rc_path}'. "
            "Place your Copernicus CDS key in ~/.cdsapirc (or set CDSAPI_RC) before downloading ERA5 data."
        )
    return rc_path


def align_6h_instantaneous_to_imd_day(
    da: Any,
    imd_dates: Sequence[date],
    time_dim: str = "valid_time",
) -> np.ndarray:
    """Average 6-hourly instantaneous steps (D-1 06, 12, 18, D 00 UTC) for each IMD date D.

    Corresponds strictly to the four 6-hourly steps inside (D-1 03:00 UTC, D 03:00 UTC].
    """
    t_vals = np.asarray(da[time_dim].values).astype("datetime64[h]")
    time_to_idx = {np.datetime64(t, "h"): i for i, t in enumerate(t_vals)}
    arr = da.values

    out_shape = (len(imd_dates),) + arr.shape[1:]
    aligned = np.full(out_shape, np.nan, dtype=np.float32)

    for d_idx, d in enumerate(imd_dates):
        d_prev = d - timedelta(days=1)
        steps = [
            np.datetime64(datetime(d_prev.year, d_prev.month, d_prev.day, 6), "h"),
            np.datetime64(datetime(d_prev.year, d_prev.month, d_prev.day, 12), "h"),
            np.datetime64(datetime(d_prev.year, d_prev.month, d_prev.day, 18), "h"),
            np.datetime64(datetime(d.year, d.month, d.day, 0), "h"),
        ]
        indices = [time_to_idx[s] for s in steps if s in time_to_idx]
        if len(indices) != 4:
            raise ValueError(
                f"Incomplete 6-hourly ERA5 coverage for IMD date {d.isoformat()}: "
                f"found {len(indices)}/4 steps ({[str(s) for s in steps]})."
            )
        aligned[d_idx] = np.mean(arr[indices], axis=0).astype(np.float32)
    return aligned


def align_hourly_evaporation_to_imd_day(
    da: Any,
    imd_dates: Sequence[date],
    time_dim: str = "valid_time",
) -> np.ndarray:
    """Sum ERA5 hourly evaporation over (D-1 03:00 UTC, D 03:00 UTC] and convert to positive kg m-2 s-1.

    ERA5 hourly `e` is accumulated in meters of water equivalent with negative = upward evaporation.
    Summing the 24 hourly accumulations from D-1 04:00 UTC through D 03:00 UTC inclusive gives
    total meters/day; multiplying by -1000.0 yields positive mm/day, then dividing by 86400.0 gives kg m-2 s-1.
    """
    t_vals = np.asarray(da[time_dim].values).astype("datetime64[h]")
    time_to_idx = {np.datetime64(t, "h"): i for i, t in enumerate(t_vals)}
    arr = da.values

    aligned = np.full((len(imd_dates),) + arr.shape[1:], np.nan, dtype=np.float32)
    for d_idx, d in enumerate(imd_dates):
        start_hr = datetime(d.year, d.month, d.day, 3) - timedelta(hours=23)  # D-1 04:00 UTC
        steps = [np.datetime64(start_hr + timedelta(hours=h), "h") for h in range(24)]
        indices = [time_to_idx[s] for s in steps if s in time_to_idx]
        if len(indices) != 24:
            raise ValueError(
                f"Incomplete hourly evaporation for IMD date {d.isoformat()}: found {len(indices)}/24 steps."
            )
        evap_m_day = -np.sum(arr[indices], axis=0)  # Positive upward, meters/day
        evap_mm_day = evap_m_day * 1000.0
        aligned[d_idx] = convert_units(evap_mm_day, "mm/day", "kg m-2 s-1").astype(np.float32)
    return aligned


def compute_dw_dt_from_03utc_tcwv(
    da_tcwv_03: Any,
    imd_dates: Sequence[date],
    time_dim: str = "valid_time",
) -> np.ndarray:
    """Compute dW/dt = (tcwv(D 03:00 UTC) - tcwv(D-1 03:00 UTC)) / 86400 in kg m-2 s-1."""
    t_vals = np.asarray(da_tcwv_03[time_dim].values).astype("datetime64[h]")
    time_to_idx = {np.datetime64(t, "h"): i for i, t in enumerate(t_vals)}
    arr = da_tcwv_03.values

    out = np.full((len(imd_dates),) + arr.shape[1:], np.nan, dtype=np.float32)
    for d_idx, d in enumerate(imd_dates):
        t_end = np.datetime64(datetime(d.year, d.month, d.day, 3), "h")
        d_prev = d - timedelta(days=1)
        t_start = np.datetime64(datetime(d_prev.year, d_prev.month, d_prev.day, 3), "h")
        if t_start not in time_to_idx or t_end not in time_to_idx:
            raise ValueError(
                f"Missing 03:00 UTC tcwv boundary for IMD date {d.isoformat()} "
                f"(need {t_start} and {t_end})."
            )
        out[d_idx] = ((arr[time_to_idx[t_end]] - arr[time_to_idx[t_start]]) / 86400.0).astype(np.float32)
    return out


def _open_cds_netcdf(path: Path) -> Any:
    """Open a CDS-downloaded NetCDF file, transparently extracting if CDS wrapped it in a .zip."""
    import zipfile
    import xarray as xr

    if zipfile.is_zipfile(path):
        extract_dir = path.with_suffix(".unzipped")
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(extract_dir)
        nc_files = sorted(extract_dir.glob("*.nc"))
        if not nc_files:
            raise FileNotFoundError(f"CDS archive {path} contained no .nc files.")
        datasets = [xr.open_dataset(f) for f in nc_files]
        return xr.merge(datasets, compat="override")
    return xr.open_dataset(path)


def _detect_time_dim(da: Any) -> str:
    for cand in ("valid_time", "time"):
        if cand in da.dims or cand in da.coords:
            return cand
    raise KeyError(f"Could not find time dimension among dims={da.dims}.")


def _normalize_lat_lon_orientation(ds: Any, target_lats: np.ndarray, target_lons: np.ndarray) -> Any:
    """Sort latitude/longitude ascending and align strictly by coordinate labels (no interpolation)."""
    lat_name = "latitude" if "latitude" in ds.dims else "lat"
    lon_name = "longitude" if "longitude" in ds.dims else "lon"
    ds = ds.sortby(lat_name).sortby(lon_name)

    # Align by exact coordinate labels (with float tolerance only for label matching, never interpolating values)
    ds_lats = np.asarray(ds[lat_name].values, dtype=np.float64)
    ds_lons = np.asarray(ds[lon_name].values, dtype=np.float64)
    t_lats = np.asarray(target_lats, dtype=np.float64)
    t_lons = np.asarray(target_lons, dtype=np.float64)

    if len(ds_lats) != len(t_lats) or not np.allclose(ds_lats, t_lats, atol=1e-4):
        ds = ds.sel({lat_name: t_lats}, method="nearest", tolerance=1e-3)
        ds = ds.assign_coords({lat_name: t_lats.astype(np.float32)})
    if len(ds_lons) != len(t_lons) or not np.allclose(ds_lons, t_lons, atol=1e-4):
        ds = ds.sel({lon_name: t_lons}, method="nearest", tolerance=1e-3)
        ds = ds.assign_coords({lon_name: t_lons.astype(np.float32)})
    return ds


def align_era5_and_imd_by_labels(era5_da: Any, imd_da: Any) -> Tuple[Any, Any]:
    """Align descending-latitude ERA5 and ascending-latitude IMD DataArrays by coordinate labels."""
    e_lat = "latitude" if "latitude" in era5_da.dims else "lat"
    e_lon = "longitude" if "longitude" in era5_da.dims else "lon"
    i_lat = "lat" if "lat" in imd_da.dims else "latitude"
    i_lon = "lon" if "lon" in imd_da.dims else "longitude"

    e_norm = era5_da.rename({e_lat: "lat", e_lon: "lon"}).sortby("lat").sortby("lon")
    i_norm = imd_da.rename({i_lat: "lat", i_lon: "lon"}).sortby("lat").sortby("lon")

    # Match floating coordinates to 1e-4 deg precision for exact label join
    e_norm = e_norm.assign_coords(
        lat=np.round(e_norm["lat"].values.astype(np.float64), 4),
        lon=np.round(e_norm["lon"].values.astype(np.float64), 4),
    )
    i_norm = i_norm.assign_coords(
        lat=np.round(i_norm["lat"].values.astype(np.float64), 4),
        lon=np.round(i_norm["lon"].values.astype(np.float64), 4),
    )

    import xarray as xr

    e_aligned, i_aligned = xr.align(e_norm, i_norm, join="inner")
    if e_aligned["lat"].size == 0 or e_aligned["lon"].size == 0:
        raise ValueError("ERA5 and IMD DataArrays have zero overlapping coordinate labels.")
    return e_aligned, i_aligned


def _job_matches_request(job_meta: Mapping[str, Any], dataset: str, request: Mapping[str, Any]) -> bool:
    """Return True if an existing CDS job matches dataset and request ids."""
    if job_meta.get("processID") != dataset:
        return False
    # Check via request metadata if available on job detail
    req_ids = job_meta.get("metadata", {}).get("request", {}).get("ids")
    if not isinstance(req_ids, Mapping):
        return False

    def _norm(val: Any) -> Any:
        if isinstance(val, (list, tuple)):
            return [str(x) for x in val]
        return str(val)

    for key in ("variable", "year", "month", "day", "time", "area", "grid", "pressure_level"):
        if key in request:
            if _norm(req_ids.get(key)) != _norm(request.get(key)):
                return False
        elif key in req_ids and req_ids.get(key):
            return False
    return True


def _retrieve_or_reattach(
    client: Any,
    dataset: str,
    request: Mapping[str, Any],
    target_path: Path,
) -> Path:
    """Use local cache if present, reattach to matching active/successful CDS job, or submit one request."""
    if target_path.exists():
        print(f"[cds] Using cached file: {target_path}")
        return target_path

    # Check existing CDS jobs and reattach instead of submitting duplicates or cancelling
    try:
        jobs_resp = client.client.get_jobs()
        jobs_list = jobs_resp.json.get("jobs", []) if hasattr(jobs_resp, "json") else []
        for job in jobs_list:
            status = str(job.get("status", "")).lower()
            if job.get("processID") != dataset or status not in ("accepted", "running", "successful"):
                continue
            job_id = job.get("jobID")
            if not job_id:
                continue
            remote = client.client.get_remote(job_id)
            detail = remote.json if hasattr(remote, "json") else {}
            if _job_matches_request(detail, dataset, request):
                print(f"[cds] Reattaching to existing CDS job {job_id} (status={status}) -> {target_path.name}")
                remote.download(str(target_path))
                return target_path
    except Exception as exc:
        print(f"[cds] Note: could not inspect existing CDS jobs ({exc}); submitting request directly.")

    print(f"[cds] Submitting new CDS request -> {target_path.name}")
    client.retrieve(dataset, dict(request), str(target_path))
    return target_path


def download_imd_rain_range(
    start_date: date,
    end_date: date,
    raw_dir: str | Path = "data/raw/imd",
    target_lats: Optional[np.ndarray] = None,
    target_lons: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Download IMD 0.25-deg gridded daily rainfall via imdlib and slice to target region/dates.

    Returns:
        (rain_kg_m2_s [N_days, H, W], lats [H], lons [W]) with NaN marking sea/missing IMD cells.
    """
    try:
        import imdlib as imd
    except ImportError as exc:
        raise ImportError("imdlib is required to download real IMD rainfall data.") from exc

    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    years = sorted({start_date.year, end_date.year})
    if len(years) == 1:
        y0 = y1 = years[0]
    else:
        y0, y1 = min(years), max(years)

    # imdlib downloads <raw_dir>/rain/<year>.grd when fn_format='yearwise'
    data = imd.get_data("rain", y0, y1, fn_format="yearwise", file_dir=str(raw_path))
    ds = data.get_xarray()
    rain_var = "rain" if "rain" in ds.data_vars else list(ds.data_vars)[0]
    da = ds[rain_var]
    # IMD uses negative sentinel (e.g., -999.0) or NaN for sea/missing cells
    da = da.where((da >= 0.0) & (da < 5000.0))

    lat_name = "lat" if "lat" in da.dims else "latitude"
    lon_name = "lon" if "lon" in da.dims else "longitude"
    da = da.sortby(lat_name).sortby(lon_name)

    if target_lats is not None and target_lons is not None:
        da = da.sel({lat_name: target_lats, lon_name: target_lons}, method="nearest")

    # Select exact date sequence
    date_strs = [
        (start_date + timedelta(days=i)).isoformat()
        for i in range((end_date - start_date).days + 1)
    ]
    da_sel = da.sel(time=date_strs)
    rain_mm_day = da_sel.values.astype(np.float32)
    rain_si = convert_units(rain_mm_day, "mm/day", "kg m-2 s-1").astype(np.float32)
    return rain_si, da_sel[lat_name].values.astype(np.float32), da_sel[lon_name].values.astype(np.float32)


def download_era5_cds_range(
    start_date: date,
    end_date: date,
    raw_era5_dir: str | Path = "data/raw/era5_cds",
    srtm_path: Optional[str | Path] = None,
    confirm_download: bool = True,
    tcwv03_override_path: Optional[str | Path] = None,
    tcwv03_source_label: str = "cds",
) -> Dict[str, Any]:
    """Download ERA5 via CDS API for [start_date - 1d .. end_date] and align daily to 03:00 UTC.

    Never fabricates data on missing credentials or failed downloads.
    """
    ensure_cds_credentials()
    try:
        import cdsapi
        import xarray as xr
    except ImportError as exc:
        raise ImportError("cdsapi, xarray, and netCDF4 are required for ERA5 CDS downloads.") from exc

    target_lats = np.arange(6.5, 15.0 + 1e-6, 0.25, dtype=np.float32)
    target_lons = np.arange(72.0, 80.0 + 1e-6, 0.25, dtype=np.float32)

    est = estimate_cds_request_size(start_date, end_date, len(target_lats), len(target_lons))
    print(est.summary_text())
    if not confirm_download:
        return {"estimate": est, "downloaded": False}

    out_dir = Path(raw_era5_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fetch_start = start_date - timedelta(days=1)
    all_dates = [fetch_start + timedelta(days=i) for i in range((end_date - fetch_start).days + 1)]
    years = sorted({str(d.year) for d in all_dates})
    months = sorted({f"{d.month:02d}" for d in all_dates})
    days = sorted({f"{d.day:02d}" for d in all_dates})

    tag = f"{start_date.isoformat()}_{end_date.isoformat()}"
    pl_nc = out_dir / f"era5_pl_6h_{tag}.nc"
    sl6_nc = out_dir / f"era5_sl_6h_{tag}.nc"
    evap_nc = out_dir / f"era5_evap_1h_{tag}.nc"
    tcwv03_nc = out_dir / f"era5_tcwv_03utc_{tag}.nc"

    client = cdsapi.Client()

    _retrieve_or_reattach(
        client,
        "reanalysis-era5-pressure-levels",
        {
            "product_type": ["reanalysis"],
            "variable": ["u_component_of_wind", "v_component_of_wind", "specific_humidity", "temperature"],
            "pressure_level": [str(p) for p in ERA5_PRESSURE_LEVELS_HPA],
            "year": years,
            "month": months,
            "day": days,
            "time": ["00:00", "06:00", "12:00", "18:00"],
            "area": ERA5_AREA_NWSE,
            "grid": ERA5_GRID_RES,
            "data_format": "netcdf",
            "download_format": "unarchived",
        },
        pl_nc,
    )

    _retrieve_or_reattach(
        client,
        "reanalysis-era5-single-levels",
        {
            "product_type": ["reanalysis"],
            "variable": [
                "surface_pressure",
                "total_column_water_vapour",
                "vertical_integral_of_eastward_water_vapour_flux",
                "vertical_integral_of_northward_water_vapour_flux",
                "vertical_integral_of_divergence_of_moisture_flux",
                "geopotential",
            ],
            "year": years,
            "month": months,
            "day": days,
            "time": ["00:00", "06:00", "12:00", "18:00"],
            "area": ERA5_AREA_NWSE,
            "grid": ERA5_GRID_RES,
            "data_format": "netcdf",
            "download_format": "unarchived",
        },
        sl6_nc,
    )

    _retrieve_or_reattach(
        client,
        "reanalysis-era5-single-levels",
        {
            "product_type": ["reanalysis"],
            "variable": ["total_evaporation"],
            "year": years,
            "month": months,
            "day": days,
            "time": [f"{h:02d}:00" for h in range(24)],
            "area": ERA5_AREA_NWSE,
            "grid": ERA5_GRID_RES,
            "data_format": "netcdf",
            "download_format": "unarchived",
        },
        evap_nc,
    )

    if tcwv03_override_path is not None and Path(tcwv03_override_path).exists():
        tcwv03_nc = Path(tcwv03_override_path)
        print(f"[era5] Using override tcwv@03:00 ({tcwv03_source_label}): {tcwv03_nc}")
    else:
        _retrieve_or_reattach(
            client,
            "reanalysis-era5-single-levels",
            {
                "product_type": ["reanalysis"],
                "variable": ["total_column_water_vapour"],
                "year": years,
                "month": months,
                "day": days,
                "time": ["03:00"],
                "area": ERA5_AREA_NWSE,
                "grid": ERA5_GRID_RES,
                "data_format": "netcdf",
                "download_format": "unarchived",
            },
            tcwv03_nc,
        )

    imd_dates = [start_date + timedelta(days=i) for i in range((end_date - start_date).days + 1)]

    with _open_cds_netcdf(pl_nc) as ds_pl_raw, _open_cds_netcdf(sl6_nc) as ds_sl_raw, _open_cds_netcdf(evap_nc) as ds_ev_raw, _open_cds_netcdf(tcwv03_nc) as ds_w03_raw:
        ds_pl = _normalize_lat_lon_orientation(ds_pl_raw, target_lats, target_lons)
        ds_sl = _normalize_lat_lon_orientation(ds_sl_raw, target_lats, target_lons)
        ds_ev = _normalize_lat_lon_orientation(ds_ev_raw, target_lats, target_lons)
        ds_w03 = _normalize_lat_lon_orientation(ds_w03_raw, target_lats, target_lons)

        pl_tdim = _detect_time_dim(ds_pl)
        sl_tdim = _detect_time_dim(ds_sl)
        ev_tdim = _detect_time_dim(ds_ev)
        w03_tdim = _detect_time_dim(ds_w03)
        lvl_dim = "pressure_level" if "pressure_level" in ds_pl.dims else "level"

        u_da = ds_pl["u"].sel({lvl_dim: ERA5_PRESSURE_LEVELS_HPA}) if "u" in ds_pl else ds_pl["u_component_of_wind"].sel({lvl_dim: ERA5_PRESSURE_LEVELS_HPA})
        v_da = ds_pl["v"].sel({lvl_dim: ERA5_PRESSURE_LEVELS_HPA}) if "v" in ds_pl else ds_pl["v_component_of_wind"].sel({lvl_dim: ERA5_PRESSURE_LEVELS_HPA})
        q_da = ds_pl["q"].sel({lvl_dim: ERA5_PRESSURE_LEVELS_HPA}) if "q" in ds_pl else ds_pl["specific_humidity"].sel({lvl_dim: ERA5_PRESSURE_LEVELS_HPA})
        t_da = ds_pl["t"].sel({lvl_dim: ERA5_PRESSURE_LEVELS_HPA}) if "t" in ds_pl else ds_pl["temperature"].sel({lvl_dim: ERA5_PRESSURE_LEVELS_HPA})

        u_3l = align_6h_instantaneous_to_imd_day(u_da, imd_dates, time_dim=pl_tdim)  # [N, 3, H, W]
        v_3l = align_6h_instantaneous_to_imd_day(v_da, imd_dates, time_dim=pl_tdim)
        q_3l = align_6h_instantaneous_to_imd_day(q_da, imd_dates, time_dim=pl_tdim)
        t_3l = align_6h_instantaneous_to_imd_day(t_da, imd_dates, time_dim=pl_tdim)

        # Derive RH at 850, 700, 500 hPa from q, T, P
        p_pa_3l = np.array([85000.0, 70000.0, 50000.0], dtype=np.float32).reshape(1, 3, 1, 1)
        rh_3l = derive_relative_humidity_from_q_t_p(q_3l, t_3l, p_pa_3l)

        sp = align_6h_instantaneous_to_imd_day(ds_sl["sp"] if "sp" in ds_sl else ds_sl["surface_pressure"], imd_dates, time_dim=sl_tdim)
        tcwv = align_6h_instantaneous_to_imd_day(ds_sl["tcwv"] if "tcwv" in ds_sl else ds_sl["total_column_water_vapour"], imd_dates, time_dim=sl_tdim)
        viwve = align_6h_instantaneous_to_imd_day(
            ds_sl["p71.162"] if "p71.162" in ds_sl else (ds_sl["viwve"] if "viwve" in ds_sl else ds_sl["vertical_integral_of_eastward_water_vapour_flux"]),
            imd_dates,
            time_dim=sl_tdim,
        )
        viwvn = align_6h_instantaneous_to_imd_day(
            ds_sl["p72.162"] if "p72.162" in ds_sl else (ds_sl["viwvn"] if "viwvn" in ds_sl else ds_sl["vertical_integral_of_northward_water_vapour_flux"]),
            imd_dates,
            time_dim=sl_tdim,
        )
        div_f = align_6h_instantaneous_to_imd_day(
            ds_sl["vimdf"]
            if "vimdf" in ds_sl
            else (
                ds_sl["p84.162"]
                if "p84.162" in ds_sl
                else (
                    ds_sl["vimd"]
                    if "vimd" in ds_sl
                    else ds_sl["vertical_integral_of_divergence_of_moisture_flux"]
                )
            ),
            imd_dates,
            time_dim=sl_tdim,
        )

        evap_da = ds_ev["e"] if "e" in ds_ev else (ds_ev["total_evaporation"] if "total_evaporation" in ds_ev else ds_ev["evaporation"])
        evap = align_hourly_evaporation_to_imd_day(evap_da, imd_dates, time_dim=ev_tdim)

        w03_da = ds_w03["tcwv"] if "tcwv" in ds_w03 else ds_w03["total_column_water_vapour"]
        dw_dt = compute_dw_dt_from_03utc_tcwv(w03_da, imd_dates, time_dim=w03_tdim)

        # Terrain: SRTM if provided, else ERA5 surface geopotential / 9.80665
        lat_2d, lon_2d = np.meshgrid(target_lats, target_lons, indexing="ij")
        if srtm_path is not None and Path(srtm_path).exists():
            with xr.open_dataset(srtm_path) as ds_srtm:
                elev_var = "elevation" if "elevation" in ds_srtm else list(ds_srtm.data_vars)[0]
                ds_srtm_aligned = _normalize_lat_lon_orientation(ds_srtm, target_lats, target_lons)
                elevation_m = ds_srtm_aligned[elev_var].values.squeeze().astype(np.float32)
            terrain_source = f"srtm:{srtm_path}"
        else:
            z_var = "z" if "z" in ds_sl else "geopotential"
            z_vals = ds_sl[z_var].isel({sl_tdim: 0}).values.astype(np.float64)
            elevation_m = (z_vals / GRAVITY_MS2).astype(np.float32)
            terrain_source = "era5_surface_geopotential_div_9.80665"

        slope, aspect = compute_terrain_slope_aspect(elevation_m, lat_2d, lon_2d)

    return {
        "dates": imd_dates,
        "lat": target_lats,
        "lon": target_lons,
        "u_3l": u_3l,
        "v_3l": v_3l,
        "q_3l": q_3l,
        "T_3l": t_3l,
        "RH_3l": rh_3l,
        "sp": sp,
        "tcwv": tcwv,
        "viwve": viwve,
        "viwvn": viwvn,
        "evaporation": evap,
        "div_f": div_f,
        "dw_dt": dw_dt,
        "elevation": elevation_m,
        "slope": slope,
        "aspect": aspect,
        "terrain_source": terrain_source,
        "tcwv03_source": tcwv03_source_label if tcwv03_override_path is not None else "cds",
        "estimate": est,
    }


def build_yearly_cache_file(
    year: int,
    out_dir: str | Path = "data/processed/yearly",
    raw_dir: str | Path = "data/raw",
    start_date: Optional[date] = None,
    end_date: Optional[date] = None,
    srtm_path: Optional[str | Path] = None,
    overwrite: bool = False,
    tcwv03_override_path: Optional[str | Path] = None,
    tcwv03_source_label: str = "cds",
) -> Path:
    """Download, align daily to 03:00 UTC, and write atomic per-year NetCDF cache."""
    import xarray as xr

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    target_nc = out_root / f"monsoon_{year}.nc"
    if target_nc.exists() and not overwrite:
        print(f"[cache] Reusing existing cached file: {target_nc}")
        return target_nc

    s_date = start_date or date(year, 6, 1)
    e_date = end_date or date(year, 9, 30)

    era5 = download_era5_cds_range(
        start_date=s_date,
        end_date=e_date,
        raw_era5_dir=Path(raw_dir) / "era5_cds",
        srtm_path=srtm_path,
        confirm_download=True,
        tcwv03_override_path=tcwv03_override_path,
        tcwv03_source_label=tcwv03_source_label,
    )
    rain_si, _, _ = download_imd_rain_range(
        start_date=s_date,
        end_date=e_date,
        raw_dir=Path(raw_dir) / "imd",
        target_lats=era5["lat"],
        target_lons=era5["lon"],
    )

    land_mask = np.isfinite(rain_si).any(axis=0).astype(np.float32)
    kerala_mask = build_kerala_mask(era5["lat"], era5["lon"], land_mask=land_mask).astype(np.float32)

    time_coords = np.array([np.datetime64(d.isoformat()) for d in era5["dates"]])
    data_vars: Dict[str, Any] = {
        "rainfall": (("time", "lat", "lon"), rain_si, {"units": "kg m-2 s-1"}),
        "u_850": (("time", "lat", "lon"), era5["u_3l"][:, 0], {"units": "m s-1"}),
        "u_700": (("time", "lat", "lon"), era5["u_3l"][:, 1], {"units": "m s-1"}),
        "u_500": (("time", "lat", "lon"), era5["u_3l"][:, 2], {"units": "m s-1"}),
        "v_850": (("time", "lat", "lon"), era5["v_3l"][:, 0], {"units": "m s-1"}),
        "v_700": (("time", "lat", "lon"), era5["v_3l"][:, 1], {"units": "m s-1"}),
        "v_500": (("time", "lat", "lon"), era5["v_3l"][:, 2], {"units": "m s-1"}),
        "q_850": (("time", "lat", "lon"), era5["q_3l"][:, 0], {"units": "kg kg-1"}),
        "q_700": (("time", "lat", "lon"), era5["q_3l"][:, 1], {"units": "kg kg-1"}),
        "q_500": (("time", "lat", "lon"), era5["q_3l"][:, 2], {"units": "kg kg-1"}),
        "T_850": (("time", "lat", "lon"), era5["T_3l"][:, 0], {"units": "K"}),
        "T_700": (("time", "lat", "lon"), era5["T_3l"][:, 1], {"units": "K"}),
        "T_500": (("time", "lat", "lon"), era5["T_3l"][:, 2], {"units": "K"}),
        "RH_850": (("time", "lat", "lon"), era5["RH_3l"][:, 0], {"units": "1"}),
        "RH_700": (("time", "lat", "lon"), era5["RH_3l"][:, 1], {"units": "1"}),
        "RH_500": (("time", "lat", "lon"), era5["RH_3l"][:, 2], {"units": "1"}),
        "sp": (("time", "lat", "lon"), era5["sp"], {"units": "Pa"}),
        "tcwv": (("time", "lat", "lon"), era5["tcwv"], {"units": "kg m-2"}),
        "viwve": (("time", "lat", "lon"), era5["viwve"], {"units": "kg m-1 s-1"}),
        "viwvn": (("time", "lat", "lon"), era5["viwvn"], {"units": "kg m-1 s-1"}),
        # Stored in daily file so D uses past-day E_past/div_f_past and D+1 uses E/div_f/dw_dt in physical_vars only
        "E_past": (("time", "lat", "lon"), era5["evaporation"], {"units": "kg m-2 s-1"}),
        "div_f_past": (("time", "lat", "lon"), era5["div_f"], {"units": "kg m-2 s-1"}),
        "evaporation": (("time", "lat", "lon"), era5["evaporation"], {"units": "kg m-2 s-1"}),
        "div_f": (("time", "lat", "lon"), era5["div_f"], {"units": "kg m-2 s-1"}),
        "dw_dt": (("time", "lat", "lon"), era5["dw_dt"], {"units": "kg m-2 s-1"}),
        "elevation": (("lat", "lon"), era5["elevation"], {"units": "m"}),
        "slope": (("lat", "lon"), era5["slope"], {"units": "rad"}),
        "aspect": (("lat", "lon"), era5["aspect"], {"units": "rad"}),
        "land_mask": (("lat", "lon"), land_mask, {"units": "1"}),
        "kerala_mask": (("lat", "lon"), kerala_mask, {"units": "1"}),
    }

    ds_out = xr.Dataset(
        data_vars=data_vars,
        coords={"time": time_coords, "lat": era5["lat"], "lon": era5["lon"]},
        attrs={
            "title": "MONSOON-PINN daily aligned IMD + ERA5 cache",
            "day_definition": "24h ending 03:00 UTC on date D",
            "terrain_source": era5["terrain_source"],
            "tcwv03_source": era5["tcwv03_source"],
            "year": int(year),
        },
    )
    tmp_path = out_root / f"monsoon_{year}.tmp.nc"
    ds_out.to_netcdf(tmp_path)
    tmp_path.replace(target_nc)
    return target_nc
