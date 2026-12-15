# MONSOON-PINN Architecture

## 1. System Overview

MONSOON-PINN separates scientific data ingestion, neural spatiotemporal representation, differentiable atmospheric physics residuals, training orchestration, and evaluation into independent Python packages under `src/monsoon_pinn/`.

## 2. Tensor Contract

Every sample and collated batch follows a strict dictionary schema:

| Key | Shape | Physical Units (Canonical) | Description |
|---|---|---|---|
| `atmosphere` | `[B, T, C_atm, H, W]` | Variable-specific SI | Historical atmospheric fields (`u, v, q, T, RH, P`) |
| `terrain` | `[B, C_terrain, H, W]` | `m`, `rad`, `rad` | Static Western Ghats topography (`elevation, slope, aspect`) |
| `rainfall_history` | `[B, T, 1, H, W]` | `kg m-2 s-1` | Historical precipitation sequence |
| `target` | `[B, T_out, 1, H, W]` | `kg m-2 s-1` | Future target precipitation |
| `coordinates` | `[B, 2, H, W]` | `deg` (lat, lon) or `m` | Spatial coordinate grid |
| `valid_mask` | `[B, T, 1, H, W]` | Boolean/float `{0, 1}` | Observed validity mask |
| `time` | `List[dict]` | ISO-8601 + DOY/phase | Temporal metadata |
| `metadata` | `List[dict]` | — | Provenance and data flags |

## 3. Hybrid Neural Network Components (A–E)

1. **Component A (`AtmosphericEncoder`)**: Per-channel `GroupNorm` decouples heterogeneous atmospheric variables before 2D residual CNN blocks with GELU activations extract spatial dynamics per time step.
2. **Component B (`TemporalEncoder`)**: Replaceable temporal module supporting:
   - `conv_lstm`: Multi-layer 2D ConvLSTM (initial default).
   - `cnn3d`: Spatiotemporal 3D convolution.
   - `temporal_attention`: Per-grid-cell multi-head self-attention across time.
3. **Component C (`TerrainEncoder`)**: Dedicated 2D CNN encoding elevation, slope, aspect, and coordinates aligned to the atmospheric grid.
4. **Component D (`FeatureFusion`)**: Configurable fusion (`gated`, `concat_conv`, `cross_attention`) combining latest atmospheric state, temporal evolution, latest rainfall state, and optional terrain features.
5. **Component E (`RainfallPredictionHead` / `ProbabilisticPredictionHead`)**: Enforces nonnegative rainfall via Softplus (`[B, T_out, 1, H, W]`), with optional Gaussian, Gamma, or non-crossing Quantile uncertainty outputs.

## 4. Experimental Configurations (E1–E6)

- **E1 (`baseline_cnn`)**: Purely data-driven 2D CNN baseline.
- **E2 (`baseline_conv_lstm`)**: Purely data-driven ConvLSTM baseline.
- **E3 (`monsoon_pinn` + terrain, no physics)**: Tests terrain contribution (RQ2).
- **E4 (`monsoon_pinn` + physics, no terrain)**: Tests physics contribution without terrain.
- **E5 (`monsoon_pinn` + terrain + physics)**: Full hybrid model with fixed weights.
- **E6 (`monsoon_pinn` + terrain + physics + GradNorm)**: Adaptive gradient-norm loss balancing.
