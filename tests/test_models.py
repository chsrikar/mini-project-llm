"""Unit tests for baseline models, MONSOON-PINN components, probabilistic heads, and gradients."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from monsoon_pinn.models.pinn_model import MonsoonPINN, build_model
from monsoon_pinn.utils.config import load_config_bundle


def _dummy_shape_batch(b: int = 2, t_in: int = 7, c_atm: int = 21, t_out: int = 1, h: int = 12, w: int = 10) -> dict:
    return {
        "atmosphere": torch.randn(b, t_in, c_atm, h, w),
        "terrain": torch.randn(b, 3, h, w),
        "rainfall_history": torch.rand(b, t_in, 1, h, w) * 1e-4,
        "target": torch.rand(b, t_out, 1, h, w) * 1e-4,
        "coordinates": torch.rand(b, 2, h, w),
        "valid_mask": torch.ones(b, t_in, 1, h, w),
    }


@pytest.mark.parametrize("model_type", ["baseline_cnn", "baseline_lstm", "baseline_conv_lstm", "monsoon_pinn"])
def test_all_model_architectures_forward_and_nonnegative(model_type: str) -> None:
    cfg = load_config_bundle("configs")
    m_cfg = deepcopy(cfg.model)
    m_cfg["architecture"]["model_type"] = model_type
    c_atm = int(m_cfg["architecture"]["in_atmosphere_channels"])
    t_out = int(m_cfg["architecture"]["forecast_horizon"])
    model = build_model(m_cfg, input_steps=7)
    batch = _dummy_shape_batch(c_atm=c_atm, t_out=t_out)
    out = model(batch)
    pred = out["prediction"]
    assert pred.shape == (2, t_out, 1, 12, 10)
    assert torch.all(pred >= 0.0)
    pred.mean().backward()
    assert any(p.grad is not None for p in model.parameters())


@pytest.mark.parametrize("temporal_type", ["conv_lstm", "cnn3d", "temporal_attention"])
@pytest.mark.parametrize("fusion_method", ["gated", "concat_conv", "cross_attention"])
def test_replaceable_temporal_and_fusion_modules(temporal_type: str, fusion_method: str) -> None:
    cfg = load_config_bundle("configs")
    m_cfg = deepcopy(cfg.model)
    m_cfg["temporal_encoder"]["type"] = temporal_type
    m_cfg["feature_fusion"]["method"] = fusion_method
    c_atm = int(m_cfg["architecture"]["in_atmosphere_channels"])
    t_out = int(m_cfg["architecture"]["forecast_horizon"])
    model = MonsoonPINN(m_cfg)
    out = model(_dummy_shape_batch(c_atm=c_atm, t_out=t_out))
    assert out["prediction"].shape == (2, t_out, 1, 12, 10)
    assert torch.all(out["prediction"] >= 0.0)


@pytest.mark.parametrize("dist", ["gaussian", "gamma", "quantiles"])
def test_probabilistic_prediction_heads(dist: str) -> None:
    cfg = load_config_bundle("configs")
    m_cfg = deepcopy(cfg.model)
    m_cfg["prediction_head"]["probabilistic"] = True
    m_cfg["prediction_head"]["distribution"] = dist
    c_atm = int(m_cfg["architecture"]["in_atmosphere_channels"])
    t_out = int(m_cfg["architecture"]["forecast_horizon"])
    model = MonsoonPINN(m_cfg)
    out = model(_dummy_shape_batch(c_atm=c_atm, t_out=t_out))
    assert out["prediction"].shape == (2, t_out, 1, 12, 10)
    assert torch.all(out["prediction"] >= 0.0)
    if dist == "quantiles":
        q = out["quantiles"]
        assert q.shape == (2, t_out, 3, 12, 10)
        # Non-crossing quantiles check
        assert torch.all(q[:, :, 1, :, :] >= q[:, :, 0, :, :])
        assert torch.all(q[:, :, 2, :, :] >= q[:, :, 1, :, :])
    else:
        assert torch.all(out["std"] > 0.0)
