"""Temporal alignment, monsoon phase encoding, and leakage-free chronological windowing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np


def classify_monsoon_phase(month: int, day_of_year: int) -> str:
    """Classify calendar date into coarse Kerala southwest monsoon climatological phase."""
    if month in (3, 4, 5):
        return "pre_monsoon"
    if month == 6 and day_of_year <= 170:
        return "onset"
    if month in (6, 7, 8):
        return "active_southwest_monsoon"
    if month == 9:
        return "withdrawal"
    if month in (10, 11):
        return "northeast_monsoon"
    return "dry_winter"


def encode_temporal_features(timestamps: Sequence[datetime]) -> Dict[str, Any]:
    """Encode a sequence of UTC timestamps into cyclic DOY/month and monsoon phase metadata."""
    doy = np.array([ts.timetuple().tm_yday for ts in timestamps], dtype=np.float32)
    months = np.array([ts.month for ts in timestamps], dtype=np.int64)
    years = np.array([ts.year for ts in timestamps], dtype=np.int64)
    phases = [classify_monsoon_phase(int(m), int(d)) for m, d in zip(months, doy)]

    doy_rad = 2.0 * np.pi * (doy - 1.0) / 365.25
    return {
        "iso": [ts.isoformat() for ts in timestamps],
        "day_of_year": doy,
        "month": months,
        "year": years,
        "doy_sin": np.sin(doy_rad).astype(np.float32),
        "doy_cos": np.cos(doy_rad).astype(np.float32),
        "monsoon_phase": phases,
    }


@dataclass(frozen=True)
class TemporalWindow:
    """Index slice for a contiguous (T_in + T_out) spatiotemporal sample."""

    input_indices: Tuple[int, ...]
    target_indices: Tuple[int, ...]
    split: str


def build_chronological_windows(
    timestamps: Sequence[datetime],
    input_steps: int,
    forecast_horizon: int,
    expected_step_seconds: float,
    splits_cfg: Mapping[str, Sequence[int]],
    stride: int = 1,
    max_step_tolerance_ratio: float = 1.25,
) -> Dict[str, List[TemporalWindow]]:
    """Build contiguous input/target sequence windows without crossing temporal gaps or split boundaries.

    Guarantees:
    - No window spans across missing season gaps (e.g., Sept 30 to June 1).
    - No window bridges across train/val/test year boundaries (prevents data leakage).
    """
    n = len(timestamps)
    total_len = input_steps + forecast_horizon
    windows: Dict[str, List[TemporalWindow]] = {"train": [], "val": [], "test": []}

    train_range = tuple(splits_cfg.get("train_years", (0, 0)))
    val_range = tuple(splits_cfg.get("val_years", (0, 0)))
    test_range = tuple(splits_cfg.get("test_years", (0, 0)))

    def assign_split(year: int) -> str | None:
        if train_range[0] <= year <= train_range[1]:
            return "train"
        if val_range[0] <= year <= val_range[1]:
            return "val"
        if test_range[0] <= year <= test_range[1]:
            return "test"
        return None

    max_dt = expected_step_seconds * max_step_tolerance_ratio
    for start in range(0, n - total_len + 1, stride):
        end = start + total_len
        window_ts = timestamps[start:end]

        # Check contiguous time steps (no missing day/season jumps inside a sample)
        contiguous = True
        for k in range(len(window_ts) - 1):
            dt = (window_ts[k + 1] - window_ts[k]).total_seconds()
            if dt <= 0 or dt > max_dt:
                contiguous = False
                break
        if not contiguous:
            continue

        # Ensure all timestamps belong to the exact same split (zero leakage across splits)
        split_labels = {assign_split(ts.year) for ts in window_ts}
        if len(split_labels) != 1:
            continue
        split_name = next(iter(split_labels))
        if split_name is None:
            continue

        windows[split_name].append(
            TemporalWindow(
                input_indices=tuple(range(start, start + input_steps)),
                target_indices=tuple(range(start + input_steps, end)),
                split=split_name,
            )
        )
    return windows
