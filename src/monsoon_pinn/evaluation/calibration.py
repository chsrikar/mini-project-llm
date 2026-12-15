"""Probabilistic calibration, prediction interval coverage, and CRPS diagnostics."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np
from scipy.special import erf


def gaussian_crps(mean: np.ndarray, std: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Closed-form Continuous Ranked Probability Score (CRPS) for a Gaussian predictive distribution."""
    mu = np.asarray(mean, dtype=np.float64)
    sigma = np.maximum(np.asarray(std, dtype=np.float64), 1e-8)
    y = np.asarray(target, dtype=np.float64)

    z = (y - mu) / sigma
    cdf = 0.5 * (1.0 + erf(z / np.sqrt(2.0)))
    pdf = np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * pdf - 1.0 / np.sqrt(np.pi))


def compute_calibration_metrics(
    target: np.ndarray,
    lower_bound: np.ndarray,
    upper_bound: np.ndarray,
    nominal_coverage: float = 0.8,
    mean: Optional[np.ndarray] = None,
    std: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute Prediction Interval Coverage Probability (PICP), MPIW, and optional Gaussian CRPS."""
    t = np.asarray(target, dtype=np.float64)
    lo = np.asarray(lower_bound, dtype=np.float64)
    hi = np.asarray(upper_bound, dtype=np.float64)

    valid = np.isfinite(t) & np.isfinite(lo) & np.isfinite(hi)
    if mask is not None:
        valid = valid & np.broadcast_to(np.asarray(mask, dtype=bool), t.shape)

    if not valid.any():
        raise ValueError("No valid elements for calibration evaluation.")

    inside = (t >= lo) & (t <= hi)
    picp = float(np.mean(inside[valid]))
    mpiw = float(np.mean((hi - lo)[valid]))
    cal_err = float(abs(picp - nominal_coverage))

    out: Dict[str, float] = {
        "nominal_coverage": float(nominal_coverage),
        "picp": picp,
        "mpiw": mpiw,
        "coverage_error": cal_err,
    }
    if mean is not None and std is not None:
        crps_vals = gaussian_crps(mean, std, t)
        out["gaussian_crps"] = float(np.mean(crps_vals[valid]))
    return out


def evaluate_quantile_calibration(
    target: np.ndarray,
    quantile_preds: np.ndarray,
    quantiles: Sequence[float],
) -> Dict[str, float]:
    """Check empirical frequency <= q_pred for each nominal quantile q (axis -3)."""
    t = np.asarray(target, dtype=np.float64)
    qp = np.asarray(quantile_preds, dtype=np.float64)
    if qp.shape[2] != len(quantiles):
        raise ValueError(f"Expected {len(quantiles)} quantile channels at axis 2, got {qp.shape[2]}.")

    results: Dict[str, float] = {}
    abs_errs = []
    for idx, q in enumerate(quantiles):
        emp = float(np.mean(t <= qp[:, :, idx : idx + 1, :, :]))
        results[f"empirical_q_{q:.2f}"] = emp
        abs_errs.append(abs(emp - q))
    results["mean_quantile_calibration_error"] = float(np.mean(abs_errs))
    return results
