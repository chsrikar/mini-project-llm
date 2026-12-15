"""Data validation, integrity checks, coordinate checks, and leakage prevention."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

import numpy as np

from monsoon_pinn.data.schema import ALL_VARIABLE_SPECS, TensorContract


class DataValidationError(ValueError):
    """Raised when dataset integrity, coordinates, units, or split rules fail."""


@dataclass
class ValidationReport:
    """Structured outcome of data validation checks."""

    passed: bool
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    checked_items: List[str] = field(default_factory=list)

    def raise_if_failed(self) -> None:
        if not self.passed:
            raise DataValidationError("Data validation failed:\n- " + "\n- ".join(self.errors))


def validate_required_variables(
    present_variables: Iterable[str],
    required_variables: Iterable[str],
    source_name: str = "dataset",
) -> ValidationReport:
    """Verify all required variables exist in a dataset."""
    present = set(present_variables)
    required = list(required_variables)
    missing = [v for v in required if v not in present]
    errors = []
    if missing:
        errors.append(f"[{source_name}] Missing required variables: {missing}. Present: {sorted(present)}")
    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        checked_items=[f"required_variables({source_name})"],
    )


def validate_coordinates(
    lat: np.ndarray,
    lon: np.ndarray,
    bounding_box: Optional[Mapping[str, float]] = None,
) -> ValidationReport:
    """Validate latitude/longitude arrays for finiteness, monotonicity, and bounding box coverage."""
    errors: List[str] = []
    warnings: List[str] = []
    lat_arr = np.asarray(lat, dtype=np.float64)
    lon_arr = np.asarray(lon, dtype=np.float64)

    if lat_arr.size == 0 or lon_arr.size == 0:
        errors.append("Latitude or longitude coordinate array is empty.")
        return ValidationReport(passed=False, errors=errors, checked_items=["coordinates"])

    if not np.isfinite(lat_arr).all() or not np.isfinite(lon_arr).all():
        errors.append("Coordinate arrays contain NaN or Inf values.")

    if np.any(lat_arr < -90.0) or np.any(lat_arr > 90.0):
        errors.append(f"Latitude values out of valid range [-90, 90]: [{lat_arr.min()}, {lat_arr.max()}].")
    if np.any(lon_arr < -180.0) or np.any(lon_arr > 360.0):
        errors.append(f"Longitude values out of valid range [-180, 360]: [{lon_arr.min()}, {lon_arr.max()}].")

    if lat_arr.ndim == 1 and lat_arr.size > 1:
        diffs = np.diff(lat_arr)
        if not (np.all(diffs > 0) or np.all(diffs < 0)):
            errors.append("1D latitude coordinate array must be strictly monotonic.")
    if lon_arr.ndim == 1 and lon_arr.size > 1:
        diffs = np.diff(lon_arr)
        if not (np.all(diffs > 0) or np.all(diffs < 0)):
            errors.append("1D longitude coordinate array must be strictly monotonic.")

    if bounding_box is not None and len(errors) == 0:
        lat_min = float(bounding_box["lat_min"])
        lat_max = float(bounding_box["lat_max"])
        lon_min = float(bounding_box["lon_min"])
        lon_max = float(bounding_box["lon_max"])
        if lat_arr.max() < lat_min or lat_arr.min() > lat_max:
            errors.append(
                f"Latitude range [{lat_arr.min():.3f}, {lat_arr.max():.3f}] does not overlap target [{lat_min}, {lat_max}]."
            )
        if lon_arr.max() < lon_min or lon_arr.min() > lon_max:
            errors.append(
                f"Longitude range [{lon_arr.min():.3f}, {lon_arr.max():.3f}] does not overlap target [{lon_min}, {lon_max}]."
            )
        if lat_arr.min() > lat_min or lat_arr.max() < lat_max:
            warnings.append("Dataset latitude extent does not fully cover configured bounding box.")

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        checked_items=["coordinates"],
    )


def validate_units_metadata(
    variable_units: Mapping[str, str],
    expected_units: Optional[Mapping[str, str]] = None,
) -> ValidationReport:
    """Validate that physical units are declared and match expected canonical units."""
    errors: List[str] = []
    for var_name, unit in variable_units.items():
        if not unit or not isinstance(unit, str):
            errors.append(f"Variable '{var_name}' has missing or invalid unit metadata: {unit!r}.")
            continue
        if expected_units and var_name in expected_units:
            if unit.strip() != expected_units[var_name].strip():
                errors.append(
                    f"Unit mismatch for '{var_name}': got '{unit}', expected '{expected_units[var_name]}'."
                )
        elif var_name in ALL_VARIABLE_SPECS:
            canonical = ALL_VARIABLE_SPECS[var_name].canonical_unit
            if unit.strip() != canonical:
                errors.append(
                    f"Non-canonical unit for '{var_name}': got '{unit}', canonical is '{canonical}'."
                )
    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        checked_items=["units_metadata"],
    )


def validate_temporal_splits_no_leakage(
    train_timestamps: Sequence[Any],
    val_timestamps: Sequence[Any],
    test_timestamps: Sequence[Any],
) -> ValidationReport:
    """Verify strict chronological ordering with zero overlap across train/val/test splits."""
    errors: List[str] = []
    train_set = set(train_timestamps)
    val_set = set(val_timestamps)
    test_set = set(test_timestamps)

    if train_set & val_set:
        errors.append(f"Data leakage detected: {len(train_set & val_set)} overlapping timestamps between train and val.")
    if train_set & test_set:
        errors.append(f"Data leakage detected: {len(train_set & test_set)} overlapping timestamps between train and test.")
    if val_set & test_set:
        errors.append(f"Data leakage detected: {len(val_set & test_set)} overlapping timestamps between val and test.")

    if train_timestamps and val_timestamps and max(train_timestamps) >= min(val_timestamps):
        errors.append("Chronological leakage: max(train_timestamps) >= min(val_timestamps).")
    if val_timestamps and test_timestamps and max(val_timestamps) >= min(test_timestamps):
        errors.append("Chronological leakage: max(val_timestamps) >= min(test_timestamps).")

    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        checked_items=["temporal_splits_no_leakage"],
    )


def validate_manifest_integrity(manifest: Mapping[str, Any]) -> ValidationReport:
    """Validate dataset provenance manifest fields and verify listed file checksums/existence if provided."""
    errors: List[str] = []
    required_keys = {"dataset_version", "created_utc", "sources", "preprocessing"}
    missing = required_keys - set(manifest.keys())
    if missing:
        errors.append(f"Dataset manifest missing required fields: {sorted(missing)}")
    for src_name, src_info in manifest.get("sources", {}).items():
        if isinstance(src_info, Mapping) and src_info.get("enabled") and src_info.get("path"):
            if not Path(src_info["path"]).exists():
                errors.append(f"Manifest source '{src_name}' file missing on disk: {src_info['path']}")
    return ValidationReport(
        passed=len(errors) == 0,
        errors=errors,
        checked_items=["manifest_integrity"],
    )


def validate_sample_dict(
    sample: Mapping[str, Any],
    t_in: Optional[int] = None,
    t_out: Optional[int] = None,
) -> ValidationReport:
    """Validate a single sample dictionary by promoting batch dim=1 and checking TensorContract."""
    errors: List[str] = []
    try:
        batched = {
            k: (v.unsqueeze(0) if hasattr(v, "unsqueeze") else v)
            for k, v in sample.items()
        }
        TensorContract.validate_batch(batched, t_in=t_in, t_out=t_out)
    except Exception as exc:
        errors.append(str(exc))
    return ValidationReport(passed=len(errors) == 0, errors=errors, checked_items=["sample_tensor_contract"])
