# Dataset Integration Guide

This guide describes how to connect real scientific datasets to MONSOON-PINN once Phase 1 validation passes.

## 1. Install Geospatial Dependencies

```bash
pip install -r requirements.txt
```

This installs `xarray`, `rioxarray`, `netCDF4`, `zarr`, `rasterio`, `geopandas`, and `cartopy`.

## 2. Prepare Source Datasets

Place raw/processed datasets under `data/raw/` or `data/processed/` (never hardcode paths in Python; reference them in `configs/data.yaml`):

- **IMD Gridded Rainfall** (`sources.imd_rainfall`): Daily NetCDF (`rf` in `mm/day`).
- **NASA GPM IMERG** (`sources.gpm_rainfall`): NetCDF/HDF5 (`precipitationCal` in `mm/hr`).
- **ERA5 Atmospheric Reanalysis** (`sources.era5_atmosphere`): Zarr/NetCDF (`u, v, q, t, r, sp`, optional `z, w, e, tcwv`).
- **Digital Elevation Model (DEM)** (`sources.terrain_dem`): GeoTIFF elevation (`m`); slope and aspect (`rad`) can be computed via `compute_terrain_slope_aspect()`.

## 3. Configure Grid, Splits, and Units (`configs/data.yaml`)

1. Set `region.grid_resolution.dy_deg` and `dx_deg` to the reconciled target grid spacing after verifying dataset compatibility.
2. Enable connected sources (`enabled: true`, `path: "..."`).
3. Verify chronological split boundaries (`train_years < val_years < test_years`) so anomalous test monsoon seasons (e.g., 2018) are strictly held out.
4. Fit `ChannelNormalizer` **only** on the `train` partition and persist its JSON state alongside the dataset manifest.

## 4. Validate Before Training

```bash
python scripts/inspect_dataset.py
python scripts/validate_data.py --manifest data/manifests/your_manifest.json
```

`scripts/train.py` and `MonsoonTrainer` refuse to run until real target rainfall observations are verified.
