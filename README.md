# MONSOON-PINN

**Physics-Informed Spatiotemporal Neural Network for Kerala Monsoon Rainfall Prediction**

## Project Status (Phase 1: No-Data Infrastructure Complete)

MONSOON-PINN is currently in **Phase 1 (Data-Free Software Infrastructure)**. No datasets are bundled or downloaded, and **no model has been trained on real meteorological observations**.

### What Is Implemented

- **Configuration & Reproducibility (`configs/`, `src/monsoon_pinn/utils/`)**:
  - YAML configuration bundle (`data.yaml`, `model.yaml`, `physics.yaml`, `training.yaml`, `experiment.yaml`).
  - Seed management, deterministic flags, device detection (CPU/CUDA/MPS), structured logging, dependency snapshot capture.
- **Data Engineering & DataLoader Contracts (`src/monsoon_pinn/data/`)**:
  - Standardized PyTorch tensor contract (`atmosphere`, `terrain`, `rainfall_history`, `target`, `coordinates`, `valid_mask`, `time`, `metadata`).
  - Source adapter interfaces: `IMDRainfallDataset`, `GPMRainfallDataset`, `ERA5AtmosphereDataset`, `TerrainDataset`, and `MonsoonCompositeDataset`.
  - Unit conversion registry (`mm/day` / `mm/hr` ↔ `kg m-2 s-1`, `hPa` ↔ `Pa`, `degC` ↔ `K`, `g/kg` ↔ `kg/kg`, `%` ↔ `1`).
  - Missing-value identification with strict separation of `observed_mask` vs `imputed_mask` and gap-limit guards.
  - Training-only `ChannelNormalizer` refusing `val`/`test` fitting to prevent data leakage.
  - Chronological sequence windowing preventing gaps and cross-split leakage.
- **Neural Network Architectures (`src/monsoon_pinn/models/`)**:
  - Baselines: `BaselineCNN` (E1), `BaselineLSTM`, `BaselineConvLSTM` (E2).
  - Hybrid `MonsoonPINN`: `AtmosphericEncoder` (GroupNorm + Residual 2D CNN + GELU), replaceable `TemporalEncoder` (`conv_lstm`, `cnn3d`, `temporal_attention`), `TerrainEncoder`, `FeatureFusion` (`gated`, `concat_conv`, `cross_attention`), and nonnegative Softplus `RainfallPredictionHead` / `ProbabilisticPredictionHead` (`gaussian`, `gamma`, `quantiles`).
- **Differentiable Physics Modules (`src/monsoon_pinn/physics/`)**:
  - Moisture transport & budget residual (`MoistureTransportPhysics`).
  - Atmospheric mass continuity (`AtmosphericContinuityPhysics`, refuses to fabricate $\omega$).
  - Western Ghats kinematic orographic lifting (`OrographicLiftingPhysics`).
  - Bolton/Magnus-Tetens thermodynamic saturation diagnostics (`ThermodynamicsPhysics`).
  - Precipitation physical constraints (`PrecipitationConstraintsPhysics`).
  - Availability-aware `PhysicsLossEvaluator` with explicit approximation disclosures.
- **Training, Evaluation, Experiments & Visualization (`src/monsoon_pinn/{training,evaluation,experiments,visualization}/`)**:
  - `LossRegistry`, `CompositeObjectiveLoss`, `FixedLossWeighter`, `UncertaintyLossWeighter`, `GradNormLossWeighter`.
  - `MonsoonTrainer` with AMP, gradient clipping, gradient accumulation, early stopping, versioned checkpointing, and a strict guardrail refusing to train without real target observations.
  - Regression, IMD extreme-rainfall (POD, FAR, CSI, F1), spatial, windward/leeward, calibration/CRPS, and distribution-shift metrics.
  - E1–E6 experiment matrix, physics ablation suite, and local/MLflow `ExperimentTracker`.

### What Remains Unvalidated (Requires Real Data Connection)

- Predictive skill (RQ1–RQ5) on actual Kerala southwest monsoon seasons.
- Empirical calibration of characteristic physics scales and loss weights on observed ERA5/IMD/GPM distributions.
- Geospatial regridding throughput with large NetCDF/Zarr/GeoTIFF archives (requires installing `xarray`, `rioxarray`, `netCDF4`, `zarr`, `rasterio`, `geopandas`, `cartopy`).

## Quickstart (No-Data Mode)

```bash
python main.py --mode inspect
python main.py --mode validate
python main.py --mode test
```

Additional CLI scripts:

```bash
python scripts/inspect_dataset.py
python scripts/validate_data.py
python scripts/run_experiments.py --dry-run
```

## Documentation

- [Architecture Documentation](docs/architecture.md)
- [Mathematical Formulation](docs/mathematical_formulation.md)
- [Dataset Integration Guide](docs/dataset_integration.md)
