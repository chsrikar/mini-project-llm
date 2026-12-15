"""Optimizer builder (AdamW default)."""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import torch
import torch.nn as nn


def build_optimizer(
    parameters: Iterable[nn.Parameter],
    training_config: Mapping[str, Any],
) -> torch.optim.Optimizer:
    """Build a PyTorch optimizer from training configuration."""
    train_cfg = training_config.get("training", {})
    opt_cfg = training_config.get("optimizer", {})

    name = str(opt_cfg.get("name", "adamw")).lower().strip()
    lr = float(train_cfg.get("learning_rate", 1.0e-3))
    weight_decay = float(train_cfg.get("weight_decay", 1.0e-4))
    betas = tuple(float(b) for b in opt_cfg.get("betas", [0.9, 0.999]))
    eps = float(opt_cfg.get("eps", 1.0e-8))

    params = [p for p in parameters if p.requires_grad]
    if not params:
        raise ValueError("Cannot build optimizer with zero trainable parameters.")

    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay, betas=betas, eps=eps)
    if name == "sgd":
        momentum = float(opt_cfg.get("momentum", 0.9))
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{name}'. Supported: 'adamw', 'adam', 'sgd'.")
