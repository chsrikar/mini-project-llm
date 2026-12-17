"""Unit tests for MonsoonTrainer guardrails, evaluation metrics, experiments, and checkpointing."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from monsoon_pinn.data.base_dataset import MonsoonCompositeDataset
from monsoon_pinn.data.dataloader import build_dataloader
from monsoon_pinn.evaluation.calibration import compute_calibration_metrics
from monsoon_pinn.evaluation.distribution_shift import evaluate_distribution_shift
from monsoon_pinn.evaluation.extreme_metrics import compute_extreme_metrics, evaluate_imd_thresholds
from monsoon_pinn.evaluation.regression_metrics import compute_regression_metrics
from monsoon_pinn.evaluation.spatial_metrics import compute_spatial_metrics, evaluate_windward_leeward
from monsoon_pinn.experiments.ablation import generate_physics_ablation_suite
from monsoon_pinn.experiments.comparison import build_experiment_configs
from monsoon_pinn.experiments.reproducibility import ExperimentTracker
from monsoon_pinn.models.pinn_model import build_model
from monsoon_pinn.training.checkpoint import load_checkpoint
from monsoon_pinn.training.trainer import MissingObservationsError, MonsoonTrainer
from monsoon_pinn.utils.config import load_config_bundle


def _make_explicit_fixture_dataset(cfg: dict, c_atm: int = 21, t_out: int = 1, n_samples: int = 4) -> MonsoonCompositeDataset:
    samples = []
    for _ in range(n_samples):
        samples.append(
            {
                "atmosphere": torch.randn(7, c_atm, 8, 8),
                "terrain": torch.randn(3, 8, 8),
                "rainfall_history": torch.rand(7, 1, 8, 8) * 1e-4,
                "target": torch.rand(t_out, 1, 8, 8) * 1e-4,
                "coordinates": torch.rand(2, 8, 8) + 8.0,
                "valid_mask": torch.ones(7, 1, 8, 8),
                "time": {"note": "explicit_unit_test_fixture"},
                "metadata": {"is_synthetic_test_fixture": True},
            }
        )
    return MonsoonCompositeDataset(cfg, split="train", samples=samples, has_real_observations=False)


def test_trainer_refuses_training_without_real_observations(tmp_path: Path) -> None:
    cfg = load_config_bundle("configs")
    t_cfg = deepcopy(cfg.training)
    t_cfg["device"] = "cpu"
    t_cfg["checkpoint"]["dir"] = str(tmp_path / "ckpts")

    c_atm = int(cfg.model["architecture"]["in_atmosphere_channels"])
    t_out = int(cfg.model["architecture"]["forecast_horizon"])
    ds = _make_explicit_fixture_dataset(cfg.data, c_atm=c_atm, t_out=t_out, n_samples=2)
    loader = build_dataloader(ds, batch_size=2)
    model = build_model(cfg.model, input_steps=7)
    trainer = MonsoonTrainer(model, cfg.data, cfg.physics, t_cfg, allow_synthetic_fixture_for_test=False)

    with pytest.raises(MissingObservationsError):
        trainer.fit(loader, epochs=1)


def test_trainer_epoch_and_checkpoint_with_test_fixture_flag(tmp_path: Path) -> None:
    cfg = load_config_bundle("configs")
    t_cfg = deepcopy(cfg.training)
    t_cfg["device"] = "cpu"
    t_cfg["checkpoint"]["dir"] = str(tmp_path / "ckpts")

    c_atm = int(cfg.model["architecture"]["in_atmosphere_channels"])
    t_out = int(cfg.model["architecture"]["forecast_horizon"])
    ds = _make_explicit_fixture_dataset(cfg.data, c_atm=c_atm, t_out=t_out, n_samples=4)
    loader = build_dataloader(ds, batch_size=2)
    model = build_model(cfg.model, input_steps=7)
    trainer = MonsoonTrainer(model, cfg.data, cfg.physics, t_cfg, allow_synthetic_fixture_for_test=True)

    result = trainer.fit(loader, val_loader=loader, epochs=1)
    assert result["trained_on_real_data"] is False
    assert len(result["history"]) == 1
    assert result["best_checkpoint"] is not None

    reloaded = build_model(cfg.model, input_steps=7)
    ckpt = load_checkpoint(result["best_checkpoint"], reloaded)
    assert ckpt["epoch"] == 1


def test_evaluation_and_experiment_modules(tmp_path: Path) -> None:
    obs = np.array([[[[0.0, 10.0], [70.0, 130.0]]]])
    pred = np.array([[[[1.0, 12.0], [65.0, 120.0]]]])

    reg = compute_regression_metrics(pred, obs)
    assert reg["rmse"] > 0.0 and reg["correlation"] > 0.9

    ext = compute_extreme_metrics(pred, obs, threshold=64.5)
    assert ext["pod"] == 1.0 and ext["csi"] == 1.0

    imd = evaluate_imd_thresholds(pred, obs, thresholds_mm_day=[15.6, 64.5])
    assert "thresh_64.5" in imd

    sp = compute_spatial_metrics(pred, obs)
    assert sp["spatial_mean_rmse"] > 0.0

    ww = np.array([[[[True, True], [False, False]]]])
    lw = ~ww
    wl = evaluate_windward_leeward(pred, obs, ww, lw)
    assert "windward" in wl and "leeward" in wl

    cal = compute_calibration_metrics(obs, obs - 5.0, obs + 5.0, nominal_coverage=0.8, mean=pred, std=np.ones_like(pred) * 3.0)
    assert cal["picp"] == 1.0 and "gaussian_crps" in cal

    shift = evaluate_distribution_shift(pred, obs, pred + 2.0, obs, extreme_threshold=64.5)
    assert "rmse_delta" in shift

    cfg = load_config_bundle("configs")
    exps = build_experiment_configs(cfg.model, cfg.physics, cfg.training, cfg.experiment)
    assert len(exps) == 6
    abls = generate_physics_ablation_suite(cfg.model, cfg.physics)
    assert "without_moisture_transport" in abls

    tracker = ExperimentTracker(output_dir=tmp_path / "exp", backend="local")
    rec_path = tracker.record_run("unit_test_check", {"seed": 42}, {"rmse": reg["rmse"]})
    assert rec_path.exists()
