"""Unit tests for schemas, physical unit conversions, tensor contract, and validation."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
import torch

from monsoon_pinn.data.schema import (
    IMD_RAINFALL_CATEGORIES_MM_DAY,
    TensorContract,
    UnitConversionError,
    convert_units,
    describe_expected_schema,
)
from monsoon_pinn.data.validation import (
    validate_coordinates,
    validate_manifest_integrity,
    validate_required_variables,
    validate_temporal_splits_no_leakage,
    validate_units_metadata,
)


def test_unit_conversions() -> None:
    rain_mm_day = np.array([86.4, 0.0], dtype=np.float64)
    rain_si = convert_units(rain_mm_day, "mm/day", "kg m-2 s-1")
    assert np.allclose(rain_si, np.array([1.0e-3, 0.0]))
    assert np.allclose(convert_units(rain_si, "kg m-2 s-1", "mm/day"), rain_mm_day)

    assert np.isclose(convert_units(1000.0, "hPa", "Pa"), 100000.0)
    assert np.isclose(convert_units(26.85, "degC", "K"), 300.0)
    assert np.isclose(convert_units(85.0, "%", "1"), 0.85)
    assert np.isclose(convert_units(15.0, "g/kg", "kg kg-1"), 0.015)

    with pytest.raises(UnitConversionError):
        convert_units(1.0, "knots", "m s-1")


def test_tensor_contract_validation() -> None:
    b, t_in, t_out, ca, ct, h, w = 2, 4, 2, 6, 3, 8, 6
    batch = {
        "atmosphere": torch.zeros(b, t_in, ca, h, w),
        "terrain": torch.zeros(b, ct, h, w),
        "rainfall_history": torch.zeros(b, t_in, 1, h, w),
        "target": torch.zeros(b, t_out, 1, h, w),
        "coordinates": torch.zeros(b, 2, h, w),
        "valid_mask": torch.ones(b, t_in, 1, h, w),
        "time": [],
        "metadata": [],
    }
    TensorContract.validate_batch(batch, t_in=t_in, t_out=t_out, c_atm=ca, c_terrain=ct)

    bad = dict(batch)
    bad["terrain"] = torch.zeros(b, ct, h + 1, w)
    with pytest.raises(ValueError):
        TensorContract.validate_batch(bad)


def test_schema_and_imd_categories() -> None:
    summary = describe_expected_schema()
    assert "tensor_contract" in summary
    assert "heavy" in IMD_RAINFALL_CATEGORIES_MM_DAY
    assert IMD_RAINFALL_CATEGORIES_MM_DAY["heavy"][0] == 64.5


def test_validators_catch_missing_and_leakage() -> None:
    rep_vars = validate_required_variables(["u", "v"], ["u", "v", "q"], source_name="era5")
    assert not rep_vars.passed
    assert "q" in rep_vars.errors[0]

    lats = np.linspace(8.0, 13.0, 10)
    lons = np.linspace(74.5, 77.75, 8)
    bbox = {"lat_min": 8.0, "lat_max": 13.0, "lon_min": 74.5, "lon_max": 77.75}
    assert validate_coordinates(lats, lons, bounding_box=bbox).passed
    assert not validate_coordinates(np.array([8.0, np.nan]), lons, bounding_box=bbox).passed

    t_train = [datetime(2015, 6, 1, tzinfo=timezone.utc)]
    t_val = [datetime(2015, 6, 1, tzinfo=timezone.utc)]
    t_test = [datetime(2018, 6, 1, tzinfo=timezone.utc)]
    assert not validate_temporal_splits_no_leakage(t_train, t_val, t_test).passed

    assert not validate_units_metadata({"T": "degC"}).passed
    assert validate_units_metadata({"T": "K", "P": "Pa"}).passed
    assert not validate_manifest_integrity({"dataset_version": "0.1"}).passed
