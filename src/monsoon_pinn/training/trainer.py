"""Reusable PyTorch training engine for MONSOON-PINN with strict real-data guardrails."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from monsoon_pinn.data.base_dataset import MonsoonCompositeDataset
from monsoon_pinn.training.adaptive_loss import GradNormLossWeighter
from monsoon_pinn.training.checkpoint import save_checkpoint
from monsoon_pinn.training.early_stopping import EarlyStopping
from monsoon_pinn.training.losses import CompositeObjectiveLoss
from monsoon_pinn.training.optimizer import build_optimizer
from monsoon_pinn.training.scheduler import build_scheduler
from monsoon_pinn.utils.device import resolve_device
from monsoon_pinn.utils.logging import get_logger
from monsoon_pinn.utils.reproducibility import set_seed


class MissingObservationsError(RuntimeError):
    """Raised when training is attempted without real target rainfall observations."""


class MonsoonTrainer:
    """Modular PyTorch trainer supporting data-driven baselines and physics-informed training."""

    def __init__(
        self,
        model: nn.Module,
        data_config: Mapping[str, Any],
        physics_config: Mapping[str, Any],
        training_config: Mapping[str, Any],
        physics_enabled: bool = True,
        allow_synthetic_fixture_for_test: bool = False,
    ) -> None:
        self.data_config = dict(data_config)
        self.physics_config = dict(physics_config)
        self.training_config = dict(training_config)
        self.physics_enabled = physics_enabled
        self.allow_synthetic_fixture_for_test = allow_synthetic_fixture_for_test
        self.logger = get_logger("monsoon_pinn.trainer")

        seed = int(training_config.get("seed", 42))
        deterministic = bool(training_config.get("deterministic", True))
        set_seed(seed, deterministic=deterministic)

        self.device = resolve_device(str(training_config.get("device", "auto")))
        self.model = model.to(self.device)

        self.objective = CompositeObjectiveLoss(physics_config, training_config).to(self.device)
        all_params = list(self.model.parameters()) + list(self.objective.parameters())
        self.optimizer = build_optimizer(all_params, training_config)
        self.scheduler = build_scheduler(self.optimizer, training_config)

        train_cfg = training_config.get("training", {})
        self.epochs = int(train_cfg.get("epochs", 50))
        self.grad_clip_norm = float(train_cfg.get("gradient_clip_norm", 1.0))
        self.grad_accum_steps = max(1, int(train_cfg.get("gradient_accumulation_steps", 1)))
        self.use_amp = bool(train_cfg.get("use_amp", False)) and self.device.type == "cuda"

        es_cfg = training_config.get("early_stopping", {})
        self.early_stopping = (
            EarlyStopping(
                patience=int(es_cfg.get("patience", 10)),
                min_delta=float(es_cfg.get("min_delta", 1e-5)),
                mode=str(es_cfg.get("mode", "min")),
            )
            if bool(es_cfg.get("enabled", True))
            else None
        )

        ckpt_cfg = training_config.get("checkpoint", {})
        self.ckpt_dir = Path(str(ckpt_cfg.get("dir", "reports/checkpoints")))
        self.ckpt_prefix = str(ckpt_cfg.get("filename_prefix", "monsoon_pinn"))

    def _verify_real_observations(self, train_loader: DataLoader) -> None:
        """Enforce scientific guardrail: refuse training when real target observations are absent."""
        require_real = bool(self.data_config.get("mode", {}).get("require_real_data_for_training", True))
        dataset = train_loader.dataset
        has_real = bool(getattr(dataset, "has_real_observations", False))
        if isinstance(dataset, MonsoonCompositeDataset):
            has_real = has_real or dataset.all_required_sources_ready()

        if require_real and not has_real and not self.allow_synthetic_fixture_for_test:
            raise MissingObservationsError(
                "Training aborted: no real target rainfall observations are connected. "
                "Connect real IMD/GPM/ERA5/DEM datasets before training. "
                "MONSOON-PINN never fabricates training observations."
            )

    def _move_batch(self, batch: Mapping[str, Any]) -> Dict[str, Any]:
        moved: Dict[str, Any] = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                moved[k] = v.to(self.device)
            elif isinstance(v, Mapping):
                moved[k] = {
                    sk: sv.to(self.device) if isinstance(sv, torch.Tensor) else sv
                    for sk, sv in v.items()
                }
            else:
                moved[k] = v
        return moved

    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Run one training epoch with gradient accumulation, clipping, and loss tracking."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        totals: Dict[str, float] = {}
        steps = 0
        scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        for step_idx, raw_batch in enumerate(train_loader):
            batch = self._move_batch(raw_batch)
            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(batch)
                obj_out = self.objective(
                    outputs,
                    batch,
                    model=self.model,
                    physics_enabled=self.physics_enabled,
                )
                loss_scaled = obj_out["total_loss"] / self.grad_accum_steps

            if isinstance(self.objective.weighter, GradNormLossWeighter) and self.physics_enabled:
                shared_module = getattr(self.model, "feature_fusion", self.model)
                self.objective.weighter.update_weights_from_grad_norms(
                    obj_out["losses"],
                    obj_out["availability"],
                    list(shared_module.parameters()),
                )

            scaler.scale(loss_scaled).backward()

            if (step_idx + 1) % self.grad_accum_steps == 0 or (step_idx + 1) == len(train_loader):
                if self.grad_clip_norm > 0:
                    scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                scaler.step(self.optimizer)
                scaler.update()
                self.optimizer.zero_grad(set_to_none=True)

            totals["total_loss"] = totals.get("total_loss", 0.0) + float(obj_out["total_loss"].detach().item())
            for lname, lval in obj_out["losses"].items():
                key = f"loss/{lname}"
                totals[key] = totals.get(key, 0.0) + float(lval.detach().item())
            steps += 1

        return {k: v / max(steps, 1) for k, v in totals.items()}

    @torch.no_grad()
    def validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """Evaluate model and physics residuals on validation split."""
        self.model.eval()
        totals: Dict[str, float] = {}
        steps = 0
        kerala_sq_err = 0.0
        kerala_abs_err = 0.0
        kerala_count = 0.0
        for raw_batch in val_loader:
            batch = self._move_batch(raw_batch)
            outputs = self.model(batch)
            obj_out = self.objective(
                outputs,
                batch,
                model=self.model,
                physics_enabled=self.physics_enabled,
            )
            totals["total_loss"] = totals.get("total_loss", 0.0) + float(obj_out["total_loss"].detach().item())
            for lname, lval in obj_out["losses"].items():
                key = f"loss/{lname}"
                totals[key] = totals.get(key, 0.0) + float(lval.detach().item())
            if obj_out["physics_bundle"] is not None:
                for dk, dv in obj_out["physics_bundle"].diagnostics.items():
                    key = f"diag/{dk}"
                    totals[key] = totals.get(key, 0.0) + float(dv)

            # Score Kerala-only metrics when kerala_mask is provided
            kmask = batch.get("kerala_mask")
            if kmask is not None:
                pred = outputs["prediction"]
                tgt = batch["target"]
                m = kmask.to(dtype=pred.dtype)
                if m.ndim == 4:
                    m = m.unsqueeze(1)
                if batch.get("target_mask") is not None:
                    m = m * batch["target_mask"].to(dtype=pred.dtype)
                err = (pred - tgt) * 86400.0  # mm/day for interpretable logging
                kerala_sq_err += float(((err ** 2) * m).sum().item())
                kerala_abs_err += float((err.abs() * m).sum().item())
                kerala_count += float(m.sum().item())

            steps += 1
        metrics = {k: v / max(steps, 1) for k, v in totals.items()}
        if kerala_count > 0.0:
            metrics["kerala_rmse_mm_day"] = (kerala_sq_err / kerala_count) ** 0.5
            metrics["kerala_mae_mm_day"] = kerala_abs_err / kerala_count
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
        epochs: Optional[int] = None,
        dataset_manifest: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Execute full training loop after verifying real observations exist."""
        self._verify_real_observations(train_loader)
        num_epochs = epochs if epochs is not None else self.epochs
        history: List[Dict[str, float]] = []
        best_ckpt: Optional[Path] = None

        for epoch in range(1, num_epochs + 1):
            train_metrics = self.train_epoch(train_loader)
            val_metrics = self.validate_epoch(val_loader) if val_loader is not None else {}

            monitored = val_metrics.get("total_loss", train_metrics["total_loss"])
            if self.scheduler is not None:
                if isinstance(self.scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(monitored)
                else:
                    self.scheduler.step()

            record = {"epoch": float(epoch)}
            record.update({f"train/{k}": v for k, v in train_metrics.items()})
            record.update({f"val/{k}": v for k, v in val_metrics.items()})
            history.append(record)

            is_best = self.early_stopping.step(monitored) if self.early_stopping is not None else True
            if is_best:
                best_ckpt = save_checkpoint(
                    path=self.ckpt_dir / f"{self.ckpt_prefix}_best.pt",
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch,
                    metrics=record,
                    config={"training": self.training_config, "physics": self.physics_config},
                    dataset_manifest=dataset_manifest,
                )

            if self.early_stopping is not None and self.early_stopping.should_stop:
                self.logger.info(f"Early stopping triggered at epoch {epoch}.")
                break

        return {
            "history": history,
            "best_checkpoint": str(best_ckpt) if best_ckpt else None,
            "trained_on_real_data": not self.allow_synthetic_fixture_for_test,
        }
