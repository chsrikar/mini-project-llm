"""Visualization utilities for physics residuals and multi-term loss trajectories."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Mapping, Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_physics_residual_map(
    residual: np.ndarray,
    title: str = "Physics Residual Spatial Distribution",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 2D spatial physics residual [H, W]."""
    res = np.asarray(residual, dtype=np.float64)
    if res.ndim != 2:
        raise ValueError(f"Expected 2D residual grid [H, W], got shape {res.shape}.")

    vmax = max(float(np.abs(res).max()), 1e-8)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(res, origin="lower", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, label="Residual")
    ax.set_title(title)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig


def plot_loss_trajectories(
    history: List[Mapping[str, float]],
    keys: Optional[List[str]] = None,
    title: str = "Training & Physics Loss Trajectories",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot epoch-wise loss curves from MonsoonTrainer history."""
    if not history:
        raise ValueError("Cannot plot empty training history.")

    epochs = [h.get("epoch", i + 1) for i, h in enumerate(history)]
    if keys is None:
        keys = [k for k in history[0].keys() if k != "epoch"]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for key in keys:
        vals = [h.get(key, np.nan) for h in history]
        ax.plot(epochs, vals, label=key)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
