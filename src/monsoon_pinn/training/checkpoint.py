"""Versioned model checkpointing with provenance metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch
import torch.nn as nn

from monsoon_pinn.utils.reproducibility import capture_environment


CHECKPOINT_SCHEMA_VERSION = "1.0.0"


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    epoch: int = 0,
    metrics: Optional[Mapping[str, float]] = None,
    config: Optional[Mapping[str, Any]] = None,
    dataset_manifest: Optional[Mapping[str, Any]] = None,
) -> Path:
    """Save model weights, optimizer state, metrics, and provenance metadata."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: Dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "saved_utc": datetime.now(timezone.utc).isoformat(),
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "metrics": dict(metrics or {}),
        "config": dict(config or {}),
        "dataset_manifest": dict(dataset_manifest or {}),
        "environment": capture_environment(),
    }
    torch.save(payload, out_path)
    return out_path


def load_checkpoint(
    path: str | Path,
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    map_location: str | torch.device = "cpu",
) -> Dict[str, Any]:
    """Load checkpoint into model (and optional optimizer) and return metadata payload."""
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
    payload = torch.load(ckpt_path, map_location=map_location, weights_only=False)
    model.load_state_dict(payload["model_state_dict"])
    if optimizer is not None and payload.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    return payload
