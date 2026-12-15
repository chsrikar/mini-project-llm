"""Spatial rainfall map plotting (with optional Cartopy coastline/projection support)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_rainfall_map(
    rainfall_grid: np.ndarray,
    lat_grid: Optional[np.ndarray] = None,
    lon_grid: Optional[np.ndarray] = None,
    title: str = "Kerala Monsoon Rainfall (mm/day)",
    save_path: Optional[str | Path] = None,
    use_cartopy: bool = False,
) -> plt.Figure:
    """Plot a 2D spatial rainfall field [H, W] over Kerala."""
    data = np.asarray(rainfall_grid, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D rainfall grid [H, W], got shape {data.shape}.")

    fig = plt.figure(figsize=(7, 6))
    if use_cartopy:
        try:
            import cartopy.crs as ccrs  # type: ignore
            import cartopy.feature as cfeature  # type: ignore

            ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
            ax.add_feature(cfeature.COASTLINE, linewidth=0.8)
            ax.add_feature(cfeature.BORDERS, linestyle=":", linewidth=0.6)
        except ImportError:
            ax = fig.add_subplot(1, 1, 1)
    else:
        ax = fig.add_subplot(1, 1, 1)

    if lat_grid is not None and lon_grid is not None:
        im = ax.pcolormesh(lon_grid, lat_grid, data, shading="auto", cmap="YlGnBu")
        ax.set_xlabel("Longitude (deg E)")
        ax.set_ylabel("Latitude (deg N)")
    else:
        im = ax.imshow(data, origin="lower", cmap="YlGnBu")
        ax.set_xlabel("Grid X")
        ax.set_ylabel("Grid Y")

    fig.colorbar(im, ax=ax, label="Rainfall")
    ax.set_title(title)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
