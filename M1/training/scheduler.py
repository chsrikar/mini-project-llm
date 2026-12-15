"""Linear warmup + cosine decay learning rate scheduler for M1."""

from __future__ import annotations

import math
from typing import Any

import torch


class WarmupCosineLRScheduler:
    """Step-based learning rate scheduler with linear warmup and cosine decay."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        peak_lr: float,
        min_lr: float,
        warmup_steps: int,
        max_steps: int,
    ) -> None:
        if peak_lr <= 0.0:
            raise ValueError(f"peak_lr must be positive, got {peak_lr}.")
        if min_lr < 0.0 or min_lr > peak_lr:
            raise ValueError(f"min_lr ({min_lr}) must be in [0, peak_lr ({peak_lr})].")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}.")
        if max_steps <= 0:
            raise ValueError(f"max_steps must be positive, got {max_steps}.")

        self.optimizer = optimizer
        self.peak_lr = float(peak_lr)
        self.min_lr = float(min_lr)
        self.warmup_steps = int(warmup_steps)
        self.max_steps = int(max_steps)
        self.current_step = 0
        self._last_lr = self.compute_lr(0)
        self._apply_lr(self._last_lr)

    def compute_lr(self, step: int) -> float:
        if self.warmup_steps > 0 and step < self.warmup_steps:
            # Linear warmup starting at peak_lr / warmup_steps (non-zero at step 0, or 0->peak).
            return self.peak_lr * float(step + 1) / float(self.warmup_steps)
        if step >= self.max_steps:
            return self.min_lr
        decay_steps = max(1, self.max_steps - self.warmup_steps)
        progress = float(step - self.warmup_steps) / float(decay_steps)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + (self.peak_lr - self.min_lr) * cosine

    def _apply_lr(self, lr: float) -> None:
        for group in self.optimizer.param_groups:
            group["lr"] = lr

    def step(self) -> float:
        self.current_step += 1
        lr = self.compute_lr(self.current_step)
        self._apply_lr(lr)
        self._last_lr = lr
        return lr

    def get_last_lr(self) -> list[float]:
        return [self._last_lr for _ in self.optimizer.param_groups]

    def state_dict(self) -> dict[str, Any]:
        return {
            "peak_lr": self.peak_lr,
            "min_lr": self.min_lr,
            "warmup_steps": self.warmup_steps,
            "max_steps": self.max_steps,
            "current_step": self.current_step,
            "last_lr": self._last_lr,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.peak_lr = float(state["peak_lr"])
        self.min_lr = float(state["min_lr"])
        self.warmup_steps = int(state["warmup_steps"])
        self.max_steps = int(state["max_steps"])
        self.current_step = int(state["current_step"])
        self._last_lr = float(state["last_lr"])
        self._apply_lr(self._last_lr)
