"""Evaluation metrics for regression, extreme rainfall, spatial patterns, calibration, and shift."""

from monsoon_pinn.evaluation.calibration import compute_calibration_metrics, evaluate_quantile_calibration, gaussian_crps
from monsoon_pinn.evaluation.distribution_shift import evaluate_by_monsoon_year, evaluate_distribution_shift
from monsoon_pinn.evaluation.extreme_metrics import compute_extreme_metrics, evaluate_imd_thresholds
from monsoon_pinn.evaluation.regression_metrics import compute_regression_metrics
from monsoon_pinn.evaluation.spatial_metrics import (
    compute_spatial_metrics,
    evaluate_regional_subdomains,
    evaluate_windward_leeward,
)

__all__ = [
    "compute_regression_metrics",
    "compute_extreme_metrics",
    "evaluate_imd_thresholds",
    "compute_spatial_metrics",
    "evaluate_windward_leeward",
    "evaluate_regional_subdomains",
    "compute_calibration_metrics",
    "evaluate_quantile_calibration",
    "gaussian_crps",
    "evaluate_distribution_shift",
    "evaluate_by_monsoon_year",
]
