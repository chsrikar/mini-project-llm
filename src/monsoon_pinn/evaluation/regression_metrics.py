"""Mask-aware regression metrics for rainfall prediction evaluation."""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np


def _apply_mask(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    valid = np.isfinite(p) & np.isfinite(t)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != p.shape:
            m = np.broadcast_to(m, p.shape)
        valid = valid & m
    return p[valid], t[valid]


def compute_regression_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute MAE, RMSE, MSE, R2, Mean Bias Error (MBE), and Pearson correlation."""
    p, t = _apply_mask(pred, target, mask)
    if p.size == 0:
        raise ValueError("No valid finite observations available to compute regression metrics.")

    err = p - t
    mse = float(np.mean(err ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(err)))
    mbe = float(np.mean(err))

    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((t - np.mean(t)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0

    p_std = float(np.std(p))
    t_std = float(np.std(t))
    if p_std > 1e-12 and t_std > 1e-12:
        corr = float(np.corrcoef(p, t)[0, 1])
    else:
        corr = 0.0

    return {
        "mae": mae,
        "rmse": rmse,
        "mse": mse,
        "r2": r2,
        "mbe": mbe,
        "correlation": corr,
    }
