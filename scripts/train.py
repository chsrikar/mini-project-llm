"""Training entrypoint for MONSOON-PINN (refuses execution without real target observations)."""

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
from monsoon_pinn.training.trainer import MissingObservationsError, MonsoonTrainer
from monsoon_pinn.utils.config import load_config_bundle
from monsoon_pinn.utils.logging import setup_logging


def main() -> int:
    parser = argparse.ArgumentParser(description="Train MONSOON-PINN model on real monsoon datasets.")
    parser.add_argument("--config-dir", default="configs", help="Config directory path.")
    parser.add_argument("--no-physics", action="store_true", help="Disable physics losses (Stage 1 baseline).")
    args = parser.parse_args()

    logger = setup_logging()
    cfg = load_config_bundle(args.config_dir)
    t_in = int(cfg.data["temporal"]["input_steps"])

    train_ds = MonsoonCompositeDataset(cfg.data, split="train")
    val_ds = MonsoonCompositeDataset(cfg.data, split="val")
    model = build_model(cfg.model, input_steps=t_in)
    trainer = MonsoonTrainer(
        model=model,
        data_config=cfg.data,
        physics_config=cfg.physics,
        training_config=cfg.training,
        physics_enabled=not args.no_physics,
    )

    try:
        train_loader = build_dataloader(train_ds, batch_size=int(cfg.data["dataloader"]["batch_size"]), shuffle=False)
        val_loader = build_dataloader(val_ds, batch_size=int(cfg.data["dataloader"]["batch_size"]), shuffle=False)
        trainer.fit(train_loader, val_loader=val_loader)
    except (DatasetNotConfiguredError, MissingObservationsError) as exc:
        logger.error(str(exc))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
