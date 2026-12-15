"""Optimizer builder for M1 with parameter weight-decay exclusions."""

from __future__ import annotations

import inspect

import torch

from M1.configs.m1_config import M1Config
from M1.model.transformer import M1Transformer


def build_optimizer(
    model: M1Transformer,
    cfg: M1Config,
    device: torch.device | None = None,
) -> torch.optim.AdamW:
    """Create AdamW optimizer excluding norms and embeddings from weight decay."""
    param_groups = model.parameter_groups_for_adamw(cfg.weight_decay)
    kwargs: dict[str, object] = {
        "lr": cfg.learning_rate,
        "betas": (cfg.beta1, cfg.beta2),
        "eps": cfg.adam_eps,
    }
    if device is not None and device.type == "cuda":
        sig = inspect.signature(torch.optim.AdamW)
        if "fused" in sig.parameters:
            kwargs["fused"] = True

    return torch.optim.AdamW(param_groups, **kwargs)
