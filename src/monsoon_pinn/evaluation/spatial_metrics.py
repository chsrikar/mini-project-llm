"""Spatial pattern metrics and Western Ghats windward vs leeward evaluation."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np

from monsoon_pinn.evaluation.regression_metrics import compute_regression_metrics


def compute_spatial_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute spatial RMSE map summary and mean spatial pattern correlation over [..., H, W]."""
    p = np.asarray(pred, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    if p.ndim < 2 or p.shape != t.shape:
        raise ValueError(f"Expected matching arrays with >=2 dims [..., H, W], got {p.shape} vs {t.shape}.")

    # Time/batch-averaged spatial RMSE per grid point, then domain average
    lead_axes = tuple(range(p.ndim - 2))
    if lead_axes:
        sq_err = (p - t) ** 2
        if mask is not None:
            m = np.broadcast_to(np.asarray(mask, dtype=bool), p.shape)
            denom = np.maximum(m.sum(axis=lead_axes), 1)
            rmse_map = np.sqrt(np.where(m, sq_err, 0.0).sum(axis=lead_axes) / denom)
        else:
            rmse_map = np.sqrt(np.mean(sq_err, axis=lead_axes))
    else:
        rmse_map = np.abs(p - t)

    # Spatial pattern correlation across H*W for each leading slice
    p_flat = p.reshape(-1, p.shape[-2] * p.shape[-1])
    t_flat = t.reshape(-1, t.shape[-2] * t.shape[-1])
    corrs = []
    for i in range(p_flat.shape[0]):
        ps = np.std(p_flat[i])
        ts = np.std(t_flat[i])
        if ps > 1e-12 and ts > 1e-12:
            corrs.append(float(np.corrcoef(p_flat[i], t_flat[i])[0, 1]))

    return {
        "spatial_mean_rmse": float(np.mean(rmse_map)),
        "spatial_max_rmse": float(np.max(rmse_map)),
        "spatial_pattern_correlation": float(np.mean(corrs)) if corrs else 0.0,
    }


def evaluate_windward_leeward(
    pred: np.ndarray,
    target: np.ndarray,
    windward_mask: np.ndarray,
    leeward_mask: np.ndarray,
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    """Compare rainfall prediction accuracy separately over windward and leeward regions."""
    results: Dict[str, Dict[str, float]] = {}
    ww = np.asarray(windward_mask, dtype=bool)
    lw = np.asarray(leeward_mask, dtype=bool)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        ww = ww & vm
        lw = lw & vm

    if ww.any():
        results["windward"] = compute_regression_metrics(pred, target, mask=ww)
    if lw.any():
        results["leeward"] = compute_regression_metrics(pred, target, mask=lw)
    return results


def evaluate_regional_subdomains(
    pred: np.ndarray,
    target: np.ndarray,
    region_masks: Mapping[str, np.ndarray],
    valid_mask: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, float]]:
    """Evaluate regression metrics across named geographic sub-regions (e.g., coastal, highlands)."""
    out: Dict[str, Dict[str, float]] = {}
    for name, rmask in region_masks.items():
        m = np.asarray(rmask, dtype=bool)
        if valid_mask is not None:
            m = m & np.asarray(valid_mask, dtype=bool)
        if m.any():
            out[name] = compute_regression_metrics(pred, target, mask=m)
    return out
