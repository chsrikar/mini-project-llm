"""Learning-rate scheduler factory."""

from __future__ import annotations

from typing import Any, Mapping, Optional

import torch


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    training_config: Mapping[str, Any],
) -> Optional[Any]:
    """Build a PyTorch LR scheduler from configuration, or return None if disabled."""
    sched_cfg = training_config.get("scheduler", {})
    name = str(sched_cfg.get("name", "cosine")).lower().strip()

    if name in ("none", "off", "null"):
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(sched_cfg.get("t_max", 50)),
            eta_min=float(sched_cfg.get("eta_min", 1.0e-6)),
        )
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(sched_cfg.get("factor", 0.5)),
            patience=int(sched_cfg.get("patience", 5)),
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(sched_cfg.get("step_size", 15)),
            gamma=float(sched_cfg.get("factor", 0.5)),
        )
    raise ValueError(f"Unsupported scheduler '{name}'. Supported: 'cosine', 'plateau', 'step', 'none'.")
