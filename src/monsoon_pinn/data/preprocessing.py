"""Scientific preprocessing pipeline: chunked xarray loading, unit conversion, terrain derivatives, provenance."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import numpy as np

from monsoon_pinn.data.schema import ALL_VARIABLE_SPECS, convert_units
from monsoon_pinn.data.spatial_alignment import compute_spherical_grid_spacing_meters


def open_chunked_dataset(
    path: str | Path,
    file_format: str = "netcdf",
    chunks: Optional[Mapping[str, int]] = None,
) -> Any:
    """Open a gridded NetCDF or Zarr dataset lazily with xarray chunking.

    Requires xarray (and netCDF4 or zarr). Never fabricates data if path is missing.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(f"Scientific dataset path does not exist: {src}")

    try:
        import xarray as xr
    except ImportError as exc:
        raise ImportError(
            "xarray is required to open NetCDF/Zarr datasets. Install `xarray`, `netCDF4`, and `zarr`."
        ) from exc

    fmt = file_format.lower().strip()
    chunk_arg = dict(chunks) if chunks is not None else "auto"
    if fmt in ("netcdf", "nc"):
        return xr.open_dataset(src, chunks=chunk_arg)
    if fmt == "zarr":
        return xr.open_zarr(src, chunks=chunk_arg)
    raise ValueError(f"Unsupported dataset format '{file_format}'. Supported: 'netcdf', 'zarr'.")


def standardize_variable_units(
    values: np.ndarray,
    variable_name: str,
    source_unit: str,
    target_unit: Optional[str] = None,
) -> Tuple[np.ndarray, Dict[str, str]]:
    """Convert variable array to canonical SI units and return updated unit metadata."""
    if target_unit is None:
        if variable_name not in ALL_VARIABLE_SPECS:
            raise KeyError(f"Unknown variable '{variable_name}' and no explicit target_unit provided.")
        target_unit = ALL_VARIABLE_SPECS[variable_name].canonical_unit

    converted = convert_units(values, from_unit=source_unit, to_unit=target_unit)
    meta = {
        "variable": variable_name,
        "original_unit": source_unit,
        "unit": target_unit,
    }
    return np.asarray(converted, dtype=np.float32), meta


def derive_relative_humidity_from_q_t_p(
    specific_humidity_kg_kg: np.ndarray,
    temperature_k: np.ndarray,
    pressure_pa: np.ndarray,
    clip_range: Tuple[float, float] = (0.0, 1.05),
) -> np.ndarray:
    """Derive dimensionless relative humidity RH in [0, 1] from q (kg/kg), T (K), and P (Pa).

    Uses Bolton (1980) saturation vapor pressure over liquid water:
        e_s(T) = 611.2 * exp(17.67 * (T - 273.15) / (T - 29.65))  [Pa]
        q_s(T, P) = eps * e_s / (P - (1 - eps) * e_s),  eps = 287.058 / 461.5
    """
    q = np.asarray(specific_humidity_kg_kg, dtype=np.float64)
    t = np.asarray(temperature_k, dtype=np.float64)
    p = np.asarray(pressure_pa, dtype=np.float64)

    eps = 287.058 / 461.5
    denom_t = np.maximum(t - 29.65, 10.0)
    es = 611.2 * np.exp(17.67 * (t - 273.15) / denom_t)
    denom_p = np.maximum(p - (1.0 - eps) * es, 100.0)
    qs = eps * es / denom_p
    rh = q / np.maximum(qs, 1e-8)
    return np.clip(rh, clip_range[0], clip_range[1]).astype(np.float32)


def compute_terrain_slope_aspect(
    elevation_m: np.ndarray,
    lat_grid_deg: np.ndarray,
    lon_grid_deg: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute terrain slope (rad) and aspect (rad) from elevation [H, W] using spherical metric spacing.

    Returns:
        slope: [H, W] in radians [0, pi/2]
        aspect: [H, W] in radians [-pi, pi]
    """
    elev = np.asarray(elevation_m, dtype=np.float64)
    if elev.ndim != 2:
        raise ValueError(f"elevation_m must be 2D [H, W], got shape {elev.shape}.")

    dx_m, dy_m = compute_spherical_grid_spacing_meters(lat_grid_deg, lon_grid_deg)
    dh_dy_idx, dh_dx_idx = np.gradient(elev)
    dh_dx = dh_dx_idx / dx_m
    dh_dy = dh_dy_idx / dy_m

    grad_mag = np.hypot(dh_dx, dh_dy)
    slope = np.arctan(grad_mag).astype(np.float32)
    aspect = np.arctan2(dh_dy, -dh_dx).astype(np.float32)
    return slope, aspect


def build_provenance_manifest(
    dataset_version: str,
    data_config: Mapping[str, Any],
    notes: str = "",
) -> Dict[str, Any]:
    """Create a reproducible provenance manifest describing dataset sources and preprocessing policy."""
    return {
        "dataset_version": dataset_version,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "region": data_config.get("region", {}),
        "temporal": data_config.get("temporal", {}),
        "sources": data_config.get("sources", {}),
        "preprocessing": data_config.get("preprocessing", {}),
        "notes": notes,
    }
