"""Experiment matrix (E1-E6) and physics ablation runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from monsoon_pinn.data.base_dataset import MonsoonCompositeDataset
from monsoon_pinn.experiments.ablation import generate_physics_ablation_suite, summarize_ablation_plan
from monsoon_pinn.experiments.comparison import build_experiment_configs
from monsoon_pinn.utils.config import load_config_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect or execute MONSOON-PINN E1-E6 & ablation suite.")
    parser.add_argument("--config-dir", default="configs", help="Config directory path.")
    parser.add_argument("--dry-run", action="store_true", help="Print experiment & ablation plan without training.")
    args = parser.parse_args()

    cfg = load_config_bundle(args.config_dir)
    experiments = build_experiment_configs(cfg.model, cfg.physics, cfg.training, cfg.experiment)
    ablations = generate_physics_ablation_suite(cfg.model, cfg.physics)

    if args.dry_run:
        print("=== Planned E1-E6 Experiments ===")
        for exp_id, spec in experiments.items():
            print(
                f"  - {exp_id}: model={spec['model']['architecture']['model_type']}, "
                f"terrain={spec['model']['terrain_encoder']['enabled']}, "
                f"physics={spec['physics_enabled']}, "
                f"weighting={spec['training']['loss']['adaptive_weighting']['method']}"
            )
        print("\n=== Planned Physics Ablations ===")
        print(json.dumps(summarize_ablation_plan(ablations), indent=2))
        return 0

    ds = MonsoonCompositeDataset(cfg.data, split="train")
    if not ds.all_required_sources_ready():
        print(
            "Experiment execution blocked: real rainfall, atmospheric, and terrain datasets are not connected.\n"
            "Run with --dry-run to inspect the E1-E6 and ablation configurations."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
