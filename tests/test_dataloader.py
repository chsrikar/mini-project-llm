"""Unit tests for dataset adapters, DataLoader collation, normalization, and missing-data policies."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
import torch

from monsoon_pinn.data.base_dataset import (
    DatasetNotConfiguredError,
    ERA5AtmosphereDataset,
    GPMRainfallDataset,
    IMDRainfallDataset,
    MonsoonCompositeDataset,
    TerrainDataset,
)
from monsoon_pinn.data.dataloader import build_dataloader, monsoon_collate_fn
from monsoon_pinn.data.missing_values import MissingDataError, handle_missing_values
from monsoon_pinn.data.normalization import ChannelNormalizer, NormalizationError
from monsoon_pinn.data.temporal_alignment import build_chronological_windows
from monsoon_pinn.utils.config import load_config_bundle


def _make_shape_fixture_sample(h: int = 8, w: int = 6, t_in: int = 4, t_out: int = 2, valid_val: float = 1.0) -> dict:
    return {
        "atmosphere": torch.zeros(t_in, 6, h, w),
        "terrain": torch.zeros(3, h, w),
        "rainfall_history": torch.zeros(t_in, 1, h, w),
        "target": torch.zeros(t_out, 1, h, w),
        "coordinates": torch.zeros(2, h, w),
        "valid_mask": torch.full((t_in, 1, h, w), valid_val),
        "time": {"note": "test_fixture"},
        "metadata": {"is_synthetic_test_fixture": True},
    }


def test_unconfigured_adapters_report_missing_explicitly() -> None:
    cfg = load_config_bundle("configs")
    for cls in (IMDRainfallDataset, GPMRainfallDataset, ERA5AtmosphereDataset, TerrainDataset):
        ds = cls(cfg.data)
        assert not ds.is_ready
        assert len(ds) == 0
        with pytest.raises(DatasetNotConfiguredError):
            _ = ds[0]

    comp = MonsoonCompositeDataset(cfg.data, split="train")
    assert not comp.all_required_sources_ready()
    with pytest.raises(DatasetNotConfiguredError):
        build_dataloader(comp)


def test_collate_drops_invalid_samples() -> None:
    good = _make_shape_fixture_sample(valid_val=1.0)
    bad_missing = _make_shape_fixture_sample(valid_val=0.0)
    batch = monsoon_collate_fn([good, bad_missing], drop_invalid_samples=True, max_missing_fraction=0.25)
    assert batch["atmosphere"].shape[0] == 1
    assert batch["metadata"][0]["dropped_in_batch"] == 1

    with pytest.raises(ValueError):
        monsoon_collate_fn([bad_missing], drop_invalid_samples=True)


def test_missing_value_policy_respects_gap_limit() -> None:
    # Gap of 3 consecutive steps > max_temporal_gap_steps=2 must NOT be interpolated
    arr = np.array([1.0, np.nan, np.nan, np.nan, 5.0, np.nan, 7.0], dtype=np.float32)
    out, obs_mask, imp_mask, report = handle_missing_values(
        arr,
        policy="temporal_short_interp",
        max_temporal_gap_steps=2,
        max_missing_fraction=0.7,
        time_axis=0,
    )
    assert obs_mask.tolist() == [True, False, False, False, True, False, True]
    # Because interior max gap across whole series was 3, whole series refuses interpolation
    assert not imp_mask.any()
    assert report.missing_after == 4

    # Short gap <= 2 is interpolated and strictly tracked in imputed_mask
    arr_short = np.array([1.0, np.nan, 3.0, 4.0], dtype=np.float32)
    out2, obs2, imp2, rep2 = handle_missing_values(arr_short, policy="temporal_short_interp", max_temporal_gap_steps=2)
    assert np.isclose(out2[1], 2.0)
    assert not obs2[1]
    assert imp2[1]
    assert rep2.imputed_count == 1

    with pytest.raises(MissingDataError):
        handle_missing_values(arr_short, policy="fail_on_missing")


def test_normalizer_prevents_leakage() -> None:
    norm = ChannelNormalizer(method="standard")
    x = np.arange(24, dtype=np.float32).reshape(2, 3, 2, 2)
    with pytest.raises(NormalizationError):
        norm.fit(x, channel_axis=1, split_name="val")

    norm.fit(x, channel_axis=1, split_name="train")
    x_norm = norm.transform(torch.from_numpy(x), channel_axis=1)
    x_rec = norm.inverse_transform(x_norm, channel_axis=1).numpy()
    assert np.allclose(x, x_rec, atol=1e-5)


def test_chronological_windows_prevent_gap_and_split_crossing() -> None:
    # 5 days in 2014 (train), jump to 5 days in 2015 (val)
    base_2014 = datetime(2014, 9, 26, tzinfo=timezone.utc)
    base_2015 = datetime(2015, 6, 1, tzinfo=timezone.utc)
    timestamps = [base_2014 + timedelta(days=i) for i in range(5)] + [
        base_2015 + timedelta(days=i) for i in range(5)
    ]
    windows = build_chronological_windows(
        timestamps=timestamps,
        input_steps=3,
        forecast_horizon=2,
        expected_step_seconds=86400.0,
        splits_cfg={"train_years": [2000, 2014], "val_years": [2015, 2017], "test_years": [2018, 2022]},
    )
    assert len(windows["train"]) == 1
    assert len(windows["val"]) == 1
    assert len(windows["test"]) == 0
