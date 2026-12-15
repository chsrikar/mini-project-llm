"""Evaluation entrypoint for trained MONSOON-PINN checkpoints."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from monsoon_pinn.data.base_dataset import DatasetNotConfiguredError, MonsoonCompositeDataset
from monsoon_pinn.data.dataloader import build_dataloader
from monsoon_pinn.models.pinn_model import build_model
from monsoon_pinn.training.checkpoint import load_checkpoint
from monsoon_pinn.utils.config import load_config_bundle
from monsoon_pinn.utils.logging import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a trained MONSOON-PINN checkpoint on test data.")
    parser.add_argument("--config-dir", default="configs", help="Config directory path.")
    parser.add_argument("--checkpoint", required=True, help="Path to saved .pt model checkpoint.")
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_config_bundle(args.config_dir)
    t_in = int(cfg.data["temporal"]["input_steps"])

    test_ds = MonsoonCompositeDataset(cfg.data, split="test")
    if len(test_ds) == 0 or not test_ds.all_required_sources_ready():
        logger.error(
            "Evaluation aborted: real test dataset observations are not connected. "
            "Connect test data before running evaluation."
        )
        return 1

    model = build_model(cfg.model, input_steps=t_in)
    load_checkpoint(args.checkpoint, model)
    try:
        _ = build_dataloader(test_ds, batch_size=int(cfg.data["dataloader"]["batch_size"]), shuffle=False)
    except DatasetNotConfiguredError as exc:
        logger.error(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
