"""Missing-value identification and configurable imputation policies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Tuple

import numpy as np

ImputationPolicy = Literal[
    "mask_only",
    "temporal_short_interp",
    "spatial_local_interp",
    "fail_on_missing",
]


class MissingDataError(ValueError):
    """Raised when missing data violates the configured missing-value policy."""


@dataclass(frozen=True)
class MissingValueReport:
    """Summary of missing values, observed mask, and imputed mask."""

    total_elements: int
    missing_before: int
    missing_after: int
    imputed_count: int
    missing_fraction: float
    policy_applied: str


def identify_missing(values: np.ndarray) -> np.ndarray:
    """Return boolean mask where True indicates observed finite values and False indicates missing."""
    arr = np.asarray(values)
    return np.isfinite(arr)


def _max_consecutive_false(mask_1d: np.ndarray) -> int:
    max_run = 0
    current = 0
    for valid in mask_1d:
        if not valid:
            current += 1
            if current > max_run:
                max_run = current
        else:
            current = 0
    return max_run


def handle_missing_values(
    values: np.ndarray,
    policy: ImputationPolicy = "mask_only",
    max_temporal_gap_steps: int = 2,
    max_missing_fraction: float = 0.25,
    time_axis: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, MissingValueReport]:
    """Identify and optionally impute missing values while preserving observed vs imputed masks.

    Args:
        values: Input array with NaN/Inf marking missing observations.
        policy: One of 'mask_only', 'temporal_short_interp', 'spatial_local_interp', 'fail_on_missing'.
        max_temporal_gap_steps: Maximum consecutive missing steps allowed for temporal interpolation.
        max_missing_fraction: Maximum tolerated missing fraction before raising MissingDataError.
        time_axis: Axis corresponding to time for temporal gap checks.

    Returns:
        (processed_values, observed_mask, imputed_mask, report)
    """
    arr = np.array(values, dtype=np.float32, copy=True)
    observed_mask = identify_missing(arr)
    imputed_mask = np.zeros_like(observed_mask, dtype=bool)

    total = arr.size
    missing_before = int((~observed_mask).sum())
    missing_fraction = float(missing_before / total) if total > 0 else 0.0

    if policy == "fail_on_missing" and missing_before > 0:
        raise MissingDataError(
            f"Missing data encountered ({missing_before}/{total} elements) under policy='fail_on_missing'."
        )

    if missing_fraction > max_missing_fraction:
        raise MissingDataError(
            f"Missing fraction {missing_fraction:.3f} exceeds max_missing_fraction={max_missing_fraction:.3f}."
        )

    if policy == "mask_only" or missing_before == 0:
        # Leave NaNs untouched or zero-filled only in downstream masked ops; keep observed_mask authoritative.
        report = MissingValueReport(
            total_elements=total,
            missing_before=missing_before,
            missing_after=missing_before,
            imputed_count=0,
            missing_fraction=missing_fraction,
            policy_applied=policy,
        )
        return arr, observed_mask, imputed_mask, report

    if policy == "temporal_short_interp":
        if arr.ndim < 1:
            raise MissingDataError("Temporal interpolation requires at least 1 dimension.")
        moved = np.moveaxis(arr, time_axis, 0)
        moved_obs = np.moveaxis(observed_mask, time_axis, 0)
        moved_imp = np.moveaxis(imputed_mask, time_axis, 0)

        t_len = moved.shape[0]
        flat_shape = (t_len, -1)
        vals_2d = moved.reshape(flat_shape)
        obs_2d = moved_obs.reshape(flat_shape)
        imp_2d = moved_imp.reshape(flat_shape)

        t_idx = np.arange(t_len)
        for col in range(vals_2d.shape[1]):
            col_obs = obs_2d[:, col]
            if col_obs.all() or not col_obs.any():
                continue
            # Check gap lengths strictly interior to observed bounds
            valid_indices = np.where(col_obs)[0]
            first_v, last_v = valid_indices[0], valid_indices[-1]
            interior_gap = _max_consecutive_false(col_obs[first_v : last_v + 1])
            if interior_gap > max_temporal_gap_steps:
                # Do not interpolate across large gaps; leave missing
                continue
            # Only interpolate strictly within [first_v, last_v] (never extrapolate outside)
            interp_positions = (~col_obs) & (t_idx > first_v) & (t_idx < last_v)
            if interp_positions.any():
                vals_2d[interp_positions, col] = np.interp(
                    t_idx[interp_positions], valid_indices, vals_2d[valid_indices, col]
                )
                imp_2d[interp_positions, col] = True

        arr = np.moveaxis(vals_2d.reshape(moved.shape), 0, time_axis)
        imputed_mask = np.moveaxis(imp_2d.reshape(moved.shape), 0, time_axis)

    elif policy == "spatial_local_interp":
        if arr.ndim < 2:
            raise MissingDataError("Spatial local interpolation requires at least 2 spatial dimensions (..., H, W).")
        h, w = arr.shape[-2], arr.shape[-1]
        lead_shape = arr.shape[:-2]
        flat_lead = int(np.prod(lead_shape)) if lead_shape else 1
        vals_3d = arr.reshape(flat_lead, h, w)
        obs_3d = observed_mask.reshape(flat_lead, h, w)
        imp_3d = imputed_mask.reshape(flat_lead, h, w)

        for idx in range(flat_lead):
            grid = vals_3d[idx]
            obs = obs_3d[idx]
            if obs.all() or not obs.any():
                continue
            missing_y, missing_x = np.where(~obs)
            for y, x in zip(missing_y, missing_x):
                y0, y1 = max(0, y - 1), min(h, y + 2)
                x0, x1 = max(0, x - 1), min(w, x + 2)
                patch_obs = obs[y0:y1, x0:x1]
                if patch_obs.sum() >= 2:
                    vals_3d[idx, y, x] = float(np.mean(grid[y0:y1, x0:x1][patch_obs]))
                    imp_3d[idx, y, x] = True

        arr = vals_3d.reshape(arr.shape)
        imputed_mask = imp_3d.reshape(arr.shape)
    else:
        raise ValueError(f"Unknown missing-value policy: '{policy}'.")

    missing_after = int((~(observed_mask | imputed_mask)).sum())
    imputed_count = int(imputed_mask.sum())
    report = MissingValueReport(
        total_elements=total,
        missing_before=missing_before,
        missing_after=missing_after,
        imputed_count=imputed_count,
        missing_fraction=float(missing_after / total) if total > 0 else 0.0,
        policy_applied=policy,
    )
    return arr, observed_mask, imputed_mask, report
