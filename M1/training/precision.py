"""Mixed-precision and GradScaler utilities for CUDA (T4 FP16 / Ampere+ BF16) and CPU."""

from __future__ import annotations

from contextlib import nullcontext
from typing import ContextManager

import torch


def select_device(preferred: str | None = None) -> torch.device:
    if preferred is not None:
        return torch.device(preferred)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_precision(requested: str, device: torch.device) -> tuple[str, torch.dtype]:
    """Resolve precision string ('auto'|'bf16'|'fp16'|'fp32') to (mode, torch.dtype)."""
    req = requested.lower()
    if device.type != "cuda":
        if req == "bf16":
            return "bf16", torch.bfloat16
        return "fp32", torch.float32

    if req == "auto":
        if torch.cuda.is_bf16_supported():
            return "bf16", torch.bfloat16
        return "fp16", torch.float16
    if req == "bf16":
        if not torch.cuda.is_bf16_supported():
            return "fp16", torch.float16
        return "bf16", torch.bfloat16
    if req == "fp16":
        return "fp16", torch.float16
    if req == "fp32":
        return "fp32", torch.float32
    raise ValueError(f"Unsupported precision '{requested}'.")


def autocast_context(device: torch.device, dtype: torch.dtype) -> ContextManager[None]:
    if dtype == torch.float32:
        return nullcontext()
    return torch.amp.autocast(device_type=device.type, dtype=dtype)


def create_grad_scaler(precision_mode: str, device: torch.device) -> torch.amp.GradScaler:
    enabled = device.type == "cuda" and torch.cuda.is_available() and precision_mode == "fp16"
    dev_type = "cuda" if (device.type == "cuda" and torch.cuda.is_available()) else "cpu"
    return torch.amp.GradScaler(dev_type, enabled=enabled)
