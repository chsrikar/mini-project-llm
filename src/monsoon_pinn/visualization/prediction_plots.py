"""Time-series and scatter comparison plots for rainfall predictions."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib.pyplot as plt
import numpy as np


def plot_prediction_timeseries(
    observed: np.ndarray,
    predicted: np.ndarray,
    labels: Optional[Sequence[str]] = None,
    title: str = "Domain-Mean Monsoon Rainfall Forecast vs Observation",
    save_path: Optional[str | Path] = None,
) -> plt.Figure:
    """Plot 1D observed vs predicted rainfall time series."""
    obs = np.asarray(observed, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    x = np.arange(obs.shape[0])

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(x, obs, label="Observed", linewidth=2.0, color="#1f77b4")
    ax.plot(x, pred, label="Predicted", linewidth=1.8, linestyle="--", color="#d62728")
    if labels is not None and len(labels) == len(x):
        step = max(1, len(x) // 8)
        ax.set_xticks(x[::step])
        ax.set_xticklabels([labels[i] for i in range(0, len(x), step)], rotation=25)
    ax.set_ylabel("Rainfall")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150)
    return fig
