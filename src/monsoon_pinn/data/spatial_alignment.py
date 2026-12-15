"""Spatial grid definition, coordinate mesh generation, and regridding interfaces."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Tuple

import numpy as np


EARTH_RADIUS_M = 6371000.0


@dataclass(frozen=True)
class SpatialGridSpec:
    """Configurable spatial grid specification for Kerala & Western Ghats."""

    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    height: int
    width: int
    crs: str = "EPSG:4326"
    dy_deg: Optional[float] = None
    dx_deg: Optional[float] = None

    @classmethod
    def from_config(cls, data_config: Mapping[str, Any]) -> "SpatialGridSpec":
        region = data_config.get("region", {})
        bbox = region.get("bounding_box", {})
        res = region.get("grid_resolution", {})
        lat_min = float(bbox.get("lat_min", 8.0))
        lat_max = float(bbox.get("lat_max", 13.0))
        lon_min = float(bbox.get("lon_min", 74.5))
        lon_max = float(bbox.get("lon_max", 77.75))
        dy_deg = res.get("dy_deg")
        dx_deg = res.get("dx_deg")
        if dy_deg is not None and dx_deg is not None:
            height = max(2, int(round((lat_max - lat_min) / float(dy_deg))) + 1)
            width = max(2, int(round((lon_max - lon_min) / float(dx_deg))) + 1)
        else:
            height = int(res.get("height", 32))
            width = int(res.get("width", 24))
        return cls(
            lat_min=lat_min,
            lat_max=lat_max,
            lon_min=lon_min,
            lon_max=lon_max,
            height=height,
            width=width,
            crs=str(region.get("crs", "EPSG:4326")),
            dy_deg=float(dy_deg) if dy_deg is not None else None,
            dx_deg=float(dx_deg) if dx_deg is not None else None,
        )

    def build_lat_lon_axes(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return 1D latitude and longitude coordinate arrays."""
        lats = np.linspace(self.lat_min, self.lat_max, self.height, dtype=np.float32)
        lons = np.linspace(self.lon_min, self.lon_max, self.width, dtype=np.float32)
        return lats, lons

    def build_coordinate_tensor(self) -> np.ndarray:
        """Return [2, H, W] coordinate grid where channel 0 is latitude and channel 1 is longitude."""
        lats, lons = self.build_lat_lon_axes()
        lat_grid, lon_grid = np.meshgrid(lats, lons, indexing="ij")
        return np.stack([lat_grid, lon_grid], axis=0).astype(np.float32)


def compute_spherical_grid_spacing_meters(
    lat_grid: np.ndarray,
    lon_grid: np.ndarray,
    earth_radius_m: float = EARTH_RADIUS_M,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute local zonal (dx) and meridional (dy) grid spacing in meters on a sphere.

    Args:
        lat_grid: 2D array [H, W] of latitudes in degrees.
        lon_grid: 2D array [H, W] of longitudes in degrees.
        earth_radius_m: Mean Earth radius in meters.

    Returns:
        (dx_m, dy_m) arrays of shape [H, W] in meters.
    """
    lat_rad = np.deg2rad(lat_grid.astype(np.float64))
    lon_rad = np.deg2rad(lon_grid.astype(np.float64))

    dlat = np.gradient(lat_rad, axis=0)
    dlon = np.gradient(lon_rad, axis=1)

    dy_m = earth_radius_m * np.abs(dlat)
    dx_m = earth_radius_m * np.cos(lat_rad) * np.abs(dlon)
    dx_m = np.maximum(dx_m, 1.0)
    dy_m = np.maximum(dy_m, 1.0)
    return dx_m, dy_m


def align_xarray_to_grid(
    dataset: Any,
    target_grid: SpatialGridSpec,
    lat_name: str = "lat",
    lon_name: str = "lon",
    method: str = "linear",
) -> Any:
    """Regrid an xarray Dataset/DataArray to the configured SpatialGridSpec.

    Requires `xarray` to be installed. Raises ImportError clearly if unavailable.
    """
    try:
        import xarray as xr  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "xarray is required for spatial regridding of gridded NetCDF/Zarr datasets. "
            "Install geospatial dependencies via `pip install -r requirements.txt`."
        ) from exc

    target_lats, target_lons = target_grid.build_lat_lon_axes()
    clipped = dataset.sel(
        {
            lat_name: slice(target_grid.lat_min - 1.0, target_grid.lat_max + 1.0),
            lon_name: slice(target_grid.lon_min - 1.0, target_grid.lon_max + 1.0),
        }
    )
    return clipped.interp({lat_name: target_lats, lon_name: target_lons}, method=method)
