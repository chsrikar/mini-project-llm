"""Unit tests for LossRegistry, CompositeObjectiveLoss, adaptive weighting, and gradient norms."""

from __future__ import annotations

from copy import deepcopy

import pytest
import torch

from monsoon_pinn.models.pinn_model import build_model
from monsoon_pinn.training.adaptive_loss import GradNormLossWeighter, compute_gradient_norms
from monsoon_pinn.training.losses import CompositeObjectiveLoss, LossRegistry
from monsoon_pinn.utils.config import load_config_bundle


def test_loss_registry_and_custom_registration() -> None:
    reg = LossRegistry()
    assert "mse" in reg.list_losses()
    reg.register("custom_l1", lambda p, t, **_: torch.abs(p - t).mean())
    fn = reg.get("custom_l1")
    val = fn(torch.ones(2, 2), torch.zeros(2, 2))
    assert float(val.item()) == 1.0


@pytest.mark.parametrize("weighting", ["fixed", "uncertainty", "gradnorm"])
def test_composite_loss_weighting_and_grad_norms(weighting: str) -> None:
    cfg = load_config_bundle("configs")
    t_cfg = deepcopy(cfg.training)
    t_cfg["loss"]["adaptive_weighting"]["method"] = weighting

    c_atm = int(cfg.model["architecture"]["in_atmosphere_channels"])
    t_out = int(cfg.model["architecture"]["forecast_horizon"])
    model = build_model(cfg.model, input_steps=7)
    obj = CompositeObjectiveLoss(cfg.physics, t_cfg)

    batch = {
        "atmosphere": torch.randn(2, 7, c_atm, 8, 8),
        "terrain": torch.randn(2, 3, 8, 8),
        "rainfall_history": torch.rand(2, 7, 1, 8, 8) * 1e-4,
        "target": torch.rand(2, t_out, 1, 8, 8) * 1e-4,
        "coordinates": torch.rand(2, 2, 8, 8) + 8.0,
        "valid_mask": torch.ones(2, 7, 1, 8, 8),
    }
    pvars = {
        "u": torch.ones(2, 1, 8, 8),
        "v": torch.ones(2, 1, 8, 8),
        "q": torch.full((2, 1, 8, 8), 0.015),
        "T": torch.full((2, 1, 8, 8), 300.0),
        "P": torch.full((2, 1, 8, 8), 100000.0),
    }
    out = model(batch)
    res = obj(out, batch, model=model, physical_vars=pvars, physics_enabled=True)
    assert torch.isfinite(res["total_loss"])
    assert res["availability"]["continuity"] is False
    assert res["weights"]["continuity"] == 0.0

    shared_params = list(model.feature_fusion.parameters())
    norms = compute_gradient_norms(
        {"data": res["losses"]["data"], "moisture": res["losses"]["moisture"]},
        shared_params,
    )
    assert norms["data"] >= 0.0
    assert norms["moisture"] >= 0.0

    if isinstance(obj.weighter, GradNormLossWeighter):
        obj.weighter.update_weights_from_grad_norms(res["losses"], res["availability"], shared_params)

    res["total_loss"].backward()
    assert any(p.grad is not None for p in model.parameters())
