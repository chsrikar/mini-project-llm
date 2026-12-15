"""Extreme rainfall event detection metrics (POD, FAR, CSI, Precision, Recall, F1) and IMD thresholds."""

from __future__ import annotations

from typing import Dict, Iterable, Mapping, Optional

import numpy as np

from monsoon_pinn.data.schema import IMD_RAINFALL_CATEGORIES_MM_DAY
from monsoon_pinn.evaluation.regression_metrics import _apply_mask


def compute_extreme_metrics(
    pred: np.ndarray,
    target: np.ndarray,
    threshold: float,
    mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute binary contingency metrics for rainfall >= threshold.

    Metrics: POD (Recall), FAR, CSI (Threat Score), Precision, Recall, F1.
    """
    p, t = _apply_mask(pred, target, mask)
    if p.size == 0:
        raise ValueError("No valid observations available for extreme event metrics.")

    pred_event = p >= threshold
    obs_event = t >= threshold

    hits = float(np.sum(pred_event & obs_event))
    misses = float(np.sum((~pred_event) & obs_event))
    false_alarms = float(np.sum(pred_event & (~obs_event)))

    pod = hits / (hits + misses) if (hits + misses) > 0 else 0.0
    far = false_alarms / (hits + false_alarms) if (hits + false_alarms) > 0 else 0.0
    csi = hits / (hits + misses + false_alarms) if (hits + misses + false_alarms) > 0 else 0.0
    precision = hits / (hits + false_alarms) if (hits + false_alarms) > 0 else 0.0
    recall = pod
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "hits": hits,
        "misses": misses,
        "false_alarms": false_alarms,
        "pod": pod,
        "far": far,
        "csi": csi,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def evaluate_imd_thresholds(
    pred_mm_day: np.ndarray,
    target_mm_day: np.ndarray,
    thresholds_mm_day: Optional[Iterable[float]] = None,
    mask: Optional[np.ndarray] = None,
    imd_categories: Mapping[str, tuple[float, float]] = IMD_RAINFALL_CATEGORIES_MM_DAY,
) -> Dict[str, Dict[str, float]]:
    """Evaluate contingency scores across configured or official IMD daily rainfall thresholds."""
    if thresholds_mm_day is None:
        selected = {
            name: bounds[0]
            for name, bounds in imd_categories.items()
            if bounds[0] > 0.0
        }
    else:
        selected = {f"thresh_{t}": float(t) for t in thresholds_mm_day}

    return {
        label: compute_extreme_metrics(pred_mm_day, target_mm_day, threshold=val, mask=mask)
        for label, val in selected.items()
    }
