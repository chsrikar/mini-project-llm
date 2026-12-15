"""Stage 3 ablation configuration generator for physics modules and terrain branch."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Mapping


PHYSICS_MODULE_KEYS = (
    "moisture_transport",
    "continuity",
    "orographic_lifting",
    "thermodynamics",
    "precipitation_constraints",
)


def generate_physics_ablation_suite(
    base_model_config: Mapping[str, Any],
    base_physics_config: Mapping[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Build leave-one-out and single-module physics ablation configs (RQ1, RQ2, RQ5)."""
    suite: Dict[str, Dict[str, Any]] = {}

    # Full configuration
    suite["full_pinn"] = {
        "description": "All terrain and physics modules enabled",
        "model": deepcopy(dict(base_model_config)),
        "physics": deepcopy(dict(base_physics_config)),
    }

    # No-terrain ablation (RQ2)
    no_ter_model = deepcopy(dict(base_model_config))
    no_ter_model.setdefault("terrain_encoder", {})["enabled"] = False
    suite["ablate_terrain"] = {
        "description": "Physics enabled, terrain encoder disabled",
        "model": no_ter_model,
        "physics": deepcopy(dict(base_physics_config)),
    }

    # Leave-one-out physics ablations
    for mod in PHYSICS_MODULE_KEYS:
        phys_cfg = deepcopy(dict(base_physics_config))
        if mod in phys_cfg.get("modules", {}):
            phys_cfg["modules"][mod]["enabled"] = False
        suite[f"without_{mod}"] = {
            "description": f"Leave-one-out ablation disabling '{mod}'",
            "model": deepcopy(dict(base_model_config)),
            "physics": phys_cfg,
        }

    # Purely data-driven (all physics disabled)
    no_phys = deepcopy(dict(base_physics_config))
    for mod in PHYSICS_MODULE_KEYS:
        if mod in no_phys.get("modules", {}):
            no_phys["modules"][mod]["enabled"] = False
    suite["data_only_with_terrain"] = {
        "description": "All physics constraints disabled; terrain encoder retained",
        "model": deepcopy(dict(base_model_config)),
        "physics": no_phys,
    }
    return suite


def summarize_ablation_plan(suite: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Produce a structured summary table of planned ablation runs."""
    rows: List[Dict[str, Any]] = []
    for name, cfg in suite.items():
        terrain_on = bool(cfg["model"].get("terrain_encoder", {}).get("enabled", True))
        mods = cfg["physics"].get("modules", {})
        enabled_mods = [k for k in PHYSICS_MODULE_KEYS if bool(mods.get(k, {}).get("enabled", False))]
        rows.append(
            {
                "ablation": name,
                "description": cfg["description"],
                "terrain_enabled": terrain_on,
                "enabled_physics": enabled_mods,
            }
        )
    return rows
