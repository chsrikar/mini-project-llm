"""Generalization evaluation across chronologically separated monsoon years and distribution shifts."""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np

from monsoon_pinn.evaluation.extreme_metrics import compute_extreme_metrics
from monsoon_pinn.evaluation.regression_metrics import compute_regression_metrics


def evaluate_distribution_shift(
    reference_pred: np.ndarray,
    reference_target: np.ndarray,
    shifted_pred: np.ndarray,
    shifted_target: np.ndarray,
    extreme_threshold: Optional[float] = None,
    reference_mask: Optional[np.ndarray] = None,
    shifted_mask: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Quantify performance degradation between reference monsoon seasons and out-of-distribution years."""
    ref_reg = compute_regression_metrics(reference_pred, reference_target, mask=reference_mask)
    shf_reg = compute_regression_metrics(shifted_pred, shifted_target, mask=shifted_mask)

    rel_rmse_change = (
        (shf_reg["rmse"] - ref_reg["rmse"]) / ref_reg["rmse"]
        if ref_reg["rmse"] > 1e-12
        else 0.0
    )

    out: Dict[str, object] = {
        "reference_metrics": ref_reg,
        "shifted_metrics": shf_reg,
        "rmse_delta": shf_reg["rmse"] - ref_reg["rmse"],
        "relative_rmse_shift": rel_rmse_change,
        "r2_delta": shf_reg["r2"] - ref_reg["r2"],
    }
    if extreme_threshold is not None:
        ref_ext = compute_extreme_metrics(reference_pred, reference_target, extreme_threshold, mask=reference_mask)
        shf_ext = compute_extreme_metrics(shifted_pred, shifted_target, extreme_threshold, mask=shifted_mask)
        out["reference_extreme"] = ref_ext
        out["shifted_extreme"] = shf_ext
        out["csi_delta"] = shf_ext["csi"] - ref_ext["csi"]
    return out


def evaluate_by_monsoon_year(
    predictions_by_year: Mapping[int, np.ndarray],
    targets_by_year: Mapping[int, np.ndarray],
) -> Dict[int, Dict[str, float]]:
    """Compute regression metrics separately per held-out monsoon year."""
    out: Dict[int, Dict[str, float]] = {}
    for year in sorted(targets_by_year.keys()):
        if year not in predictions_by_year:
            continue
        out[year] = compute_regression_metrics(predictions_by_year[year], targets_by_year[year])
    return out
