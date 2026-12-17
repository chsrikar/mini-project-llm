"""Configurable loss registry and composite PINN objective function."""

from __future__ import annotations

from typing import Any, Callable, Dict, Mapping, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from monsoon_pinn.physics.physics_loss import PhysicsEvaluationBundle, PhysicsLossEvaluator
from monsoon_pinn.training.adaptive_loss import (
    FixedLossWeighter,
    GradNormLossWeighter,
    UncertaintyLossWeighter,
)


def _masked_reduce(err: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
    if mask is None:
        return err.mean()
    m = mask.to(dtype=err.dtype, device=err.device)
    if m.shape[1] != err.shape[1]:
        # Broadcast input mask [B, 1, 1, H, W] to forecast horizon [B, T_out, 1, H, W]
        m = m[:, -1:, :, :, :].expand_as(err)
    denom = torch.clamp(m.sum(), min=1.0)
    return (err * m).sum() / denom


def mse_loss(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None, **_: Any) -> torch.Tensor:
    return _masked_reduce((pred - target) ** 2, mask)


def mae_loss(pred: torch.Tensor, target: torch.Tensor, mask: Optional[torch.Tensor] = None, **_: Any) -> torch.Tensor:
    return _masked_reduce(torch.abs(pred - target), mask)


def huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    delta: float = 1.0,
    **_: Any,
) -> torch.Tensor:
    err = F.huber_loss(pred, target, reduction="none", delta=delta)
    return _masked_reduce(err, mask)


def extreme_weighted_mse_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    threshold_si: float = 64.5 / 86400.0,
    multiplier: float = 2.0,
    **_: Any,
) -> torch.Tensor:
    weights = torch.where(target >= threshold_si, torch.full_like(target, multiplier), torch.ones_like(target))
    return _masked_reduce(weights * (pred - target) ** 2, mask)


def gaussian_nll_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    model_outputs: Optional[Mapping[str, torch.Tensor]] = None,
    **_: Any,
) -> torch.Tensor:
    if not model_outputs or "std" not in model_outputs:
        raise ValueError("gaussian_nll loss requires probabilistic model output containing 'std'.")
    std = torch.clamp(model_outputs["std"], min=1e-5)
    nll = 0.5 * torch.log(2.0 * torch.pi * std ** 2) + 0.5 * ((target - pred) / std) ** 2
    return _masked_reduce(nll, mask)


def pinball_quantile_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    model_outputs: Optional[Mapping[str, torch.Tensor]] = None,
    quantiles: Sequence[float] = (0.1, 0.5, 0.9),
    **_: Any,
) -> torch.Tensor:
    if not model_outputs or "quantiles" not in model_outputs:
        raise ValueError("quantile loss requires probabilistic model output containing 'quantiles'.")
    q_preds = model_outputs["quantiles"]  # [B, T_out, Q, H, W]
    q_t = torch.tensor(quantiles, dtype=q_preds.dtype, device=q_preds.device).view(1, 1, -1, 1, 1)
    diff = target - q_preds
    loss = torch.maximum(q_t * diff, (q_t - 1.0) * diff).mean(dim=2, keepdim=True)
    return _masked_reduce(loss, mask)


class LossRegistry:
    """Extensible registry of supervised rainfall loss functions."""

    def __init__(self) -> None:
        self._registry: Dict[str, Callable[..., torch.Tensor]] = {
            "mse": mse_loss,
            "mae": mae_loss,
            "huber": huber_loss,
            "extreme_weighted_mse": extreme_weighted_mse_loss,
            "gaussian_nll": gaussian_nll_loss,
            "quantile": pinball_quantile_loss,
        }

    def register(self, name: str, fn: Callable[..., torch.Tensor]) -> None:
        self._registry[name.lower().strip()] = fn

    def get(self, name: str) -> Callable[..., torch.Tensor]:
        key = name.lower().strip()
        if key not in self._registry:
            raise KeyError(f"Unknown data loss '{name}'. Registered: {sorted(self._registry.keys())}")
        return self._registry[key]

    def list_losses(self) -> list[str]:
        return sorted(self._registry.keys())


class CompositeObjectiveLoss(nn.Module):
    """Complete MONSOON-PINN objective combining supervised, physics, and regularization terms."""

    def __init__(
        self,
        physics_config: Mapping[str, Any],
        training_config: Mapping[str, Any],
        rain_scale: float = 1.0e-4,
    ) -> None:
        super().__init__()
        self.registry = LossRegistry()
        loss_cfg = training_config.get("loss", {})
        self.data_loss_name = str(loss_cfg.get("data_loss", "mse"))
        self.huber_delta = float(loss_cfg.get("huber_delta", 1.0))
        self.reg_weight = float(loss_cfg.get("regularization_weight", 0.0))
        self.rain_scale = float(physics_config.get("characteristic_scales", {}).get("rainfall_rate", rain_scale))

        self.physics_evaluator = PhysicsLossEvaluator(physics_config)

        mod_cfg = physics_config.get("modules", {})
        init_weights = {
            "data": 1.0,
            "moisture": float(mod_cfg.get("moisture_transport", {}).get("weight", 0.1)),
            "continuity": float(mod_cfg.get("continuity", {}).get("weight", 0.05)),
            "orographic": float(mod_cfg.get("orographic_lifting", {}).get("weight", 0.05)),
            "thermodynamic": float(mod_cfg.get("thermodynamics", {}).get("weight", 0.05)),
            "precipitation": float(mod_cfg.get("precipitation_constraints", {}).get("weight", 0.05)),
            "regularization": self.reg_weight,
        }

        adapt_cfg = loss_cfg.get("adaptive_weighting", {})
        method = str(adapt_cfg.get("method", "fixed")).lower().strip()
        self.weighting_method = method
        term_names = list(init_weights.keys())

        if method == "fixed":
            self.weighter: nn.Module = FixedLossWeighter(init_weights)
        elif method == "uncertainty":
            self.weighter = UncertaintyLossWeighter(term_names, init_weights=init_weights)
        elif method == "gradnorm":
            self.weighter = GradNormLossWeighter(
                term_names,
                init_weights=init_weights,
                alpha=float(adapt_cfg.get("gradnorm_alpha", 1.5)),
            )
        else:
            raise ValueError(f"Unsupported adaptive weighting method '{method}'.")

    def forward(
        self,
        model_outputs: Mapping[str, torch.Tensor],
        batch: Mapping[str, Any],
        model: Optional[nn.Module] = None,
        physical_vars: Optional[Mapping[str, torch.Tensor]] = None,
        physics_enabled: bool = True,
    ) -> Dict[str, Any]:
        pred = model_outputs["prediction"]
        target = batch["target"]
        mask = batch.get("target_mask") if batch.get("target_mask") is not None else batch.get("valid_mask")
        pvars = physical_vars if physical_vars is not None else batch.get("physical_vars")

        data_loss_fn = self.registry.get(self.data_loss_name)
        # Scale data loss by characteristic rainfall scale if predictions are in SI kg m-2 s-1
        l_data = data_loss_fn(
            pred / self.rain_scale,
            target / self.rain_scale,
            mask=mask,
            delta=self.huber_delta,
            model_outputs=model_outputs,
        )

        losses: Dict[str, torch.Tensor] = {"data": l_data}
        availability: Dict[str, bool] = {"data": True}
        physics_bundle: Optional[PhysicsEvaluationBundle] = None

        if physics_enabled:
            physics_bundle = self.physics_evaluator(pred, batch, physical_vars=pvars)
            losses.update(physics_bundle.losses)
            availability.update(physics_bundle.available_modules)
        else:
            zero = pred.sum() * 0.0
            for key in ("moisture", "continuity", "orographic", "thermodynamic", "precipitation"):
                losses[key] = zero
                availability[key] = False

        if self.reg_weight > 0.0 and model is not None:
            l2_reg = sum((p.pow(2).sum() for p in model.parameters() if p.requires_grad)) / max(
                sum(p.numel() for p in model.parameters() if p.requires_grad), 1
            )
            losses["regularization"] = l2_reg
            availability["regularization"] = True
        else:
            losses["regularization"] = pred.sum() * 0.0
            availability["regularization"] = False

        total_loss, effective_weights = self.weighter(losses, availability)

        return {
            "total_loss": total_loss,
            "losses": losses,
            "availability": availability,
            "weights": effective_weights,
            "physics_bundle": physics_bundle,
        }
