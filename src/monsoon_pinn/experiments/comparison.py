"""Experiment matrix builder for E1-E6 comparisons."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping


def build_experiment_configs(
    base_model_cfg: Mapping[str, Any],
    base_physics_cfg: Mapping[str, Any],
    base_training_cfg: Mapping[str, Any],
    experiment_cfg: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Materialize E1-E6 experiment specifications from configs/experiment.yaml."""
    specs = experiment_cfg.get("experiments", {})
    materialized: Dict[str, Dict[str, Any]] = {}

    for exp_id, exp_spec in specs.items():
        m_cfg = deepcopy(dict(base_model_cfg))
        p_cfg = deepcopy(dict(base_physics_cfg))
        t_cfg = deepcopy(dict(base_training_cfg))

        m_cfg.setdefault("architecture", {})["model_type"] = exp_spec.get("model_type", "monsoon_pinn")
        m_cfg.setdefault("terrain_encoder", {})["enabled"] = bool(exp_spec.get("use_terrain", True))

        physics_enabled = bool(exp_spec.get("physics_enabled", True))
        if not physics_enabled:
            for mod_cfg in p_cfg.get("modules", {}).values():
                if isinstance(mod_cfg, dict):
                    mod_cfg["enabled"] = False

        t_cfg.setdefault("loss", {}).setdefault("adaptive_weighting", {})["method"] = exp_spec.get(
            "adaptive_weighting", "fixed"
        )

        materialized[exp_id] = {
            "description": exp_spec.get("description", ""),
            "physics_enabled": physics_enabled,
            "model": m_cfg,
            "physics": p_cfg,
            "training": t_cfg,
        }
    return materialized


def format_comparison_table(results: Mapping[str, Mapping[str, float]]) -> List[Dict[str, Any]]:
    """Format multi-experiment evaluation results for tabular reporting."""
    rows: List[Dict[str, Any]] = []
    for exp_id, metrics in results.items():
        row: Dict[str, Any] = {"experiment": exp_id}
        row.update(metrics)
        rows.append(row)
    return rows
