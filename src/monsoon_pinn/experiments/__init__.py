"""Experiment orchestration, ablations, E1-E6 comparisons, and tracking."""

from monsoon_pinn.experiments.ablation import PHYSICS_MODULE_KEYS, generate_physics_ablation_suite, summarize_ablation_plan
from monsoon_pinn.experiments.comparison import build_experiment_configs, format_comparison_table
from monsoon_pinn.experiments.reproducibility import ExperimentTracker

__all__ = [
    "PHYSICS_MODULE_KEYS",
    "generate_physics_ablation_suite",
    "summarize_ablation_plan",
    "build_experiment_configs",
    "format_comparison_table",
    "ExperimentTracker",
]
