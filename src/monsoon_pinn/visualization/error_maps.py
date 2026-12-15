"""Spatial error, bias, and windward/leeward comparison plots."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np


def plot_spatial_error_map(
    pred: np.ndarray,
    target: np.ndarray,
    title: str = "Mean Prediction Bias (Predicted - Observed)",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 2D spatial error/bias map [H, W]."""
    bias = np.asarray(pred, dtype=np.float64) - np.asarray(target, dtype=np.float64)
    if bias.ndim != 2:
        raise ValueError(f"Expected 2D [H, W] arrays, got bias shape {bias.shape}.")

    vmax = max(float(np.abs(bias).max()), 1e-8)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(bias, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    fig.colorbar(im, ax=ax, label="Bias")
    ax.set_title(title)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
