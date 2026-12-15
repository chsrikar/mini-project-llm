"""Robust atomic checkpoint management (latest, best, periodic) and resume for M1."""

from __future__ import annotations

import json
import os
import random
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from M1.configs.m1_config import M1Config
from M1.model.transformer import M1Transformer

if TYPE_CHECKING:
    from M1.tokenizer.tokenizer import M1Tokenizer
    from M1.training.trainer import Trainer


def _capture_rng_states() -> dict[str, Any]:
    np_state = np.random.get_state()
    rng: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": (np_state[0], np_state[1].tolist(), int(np_state[2]), int(np_state[3]), float(np_state[4])),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        rng["torch_cuda"] = torch.cuda.get_rng_state_all()
    return rng


def _restore_rng_states(rng: dict[str, Any]) -> None:
    if "python" in rng:
        random.setstate(rng["python"])
    if "numpy" in rng:
        name, keys, pos, has_gauss, cached = rng["numpy"]
        np.random.set_state((name, np.array(keys, dtype=np.uint32), pos, has_gauss, cached))
    if "torch_cpu" in rng:
        torch.set_rng_state(rng["torch_cpu"].cpu())
    if "torch_cuda" in rng and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["torch_cuda"]])


def _atomic_torch_save(obj: Any, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, dest)


def _atomic_write_json(data: dict[str, Any], dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, dest)


def _model_arch_signature(cfg: M1Config) -> dict[str, Any]:
    return {
        "mode": cfg.mode,
        "vocab_size": cfg.vocab_size,
        "hidden_dim": cfg.hidden_dim,
        "num_layers": cfg.num_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_kv_heads": cfg.num_kv_heads,
        "head_dim": cfg.head_dim,
        "intermediate_dim": cfg.intermediate_dim,
        "tie_word_embeddings": cfg.tie_word_embeddings,
    }


def validate_checkpoint_compatibility(
    ckpt_dir: Path,
    cfg: M1Config,
    tokenizer_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Validate saved config and tokenizer metadata against current model/tokenizer."""
    cfg_file = ckpt_dir / "config.json"
    meta_file = ckpt_dir / "metadata.json"
    if not cfg_file.exists() or not meta_file.exists():
        raise FileNotFoundError(f"Incomplete checkpoint in {ckpt_dir}: missing config.json or metadata.json.")

    saved_cfg_dict = json.loads(cfg_file.read_text(encoding="utf-8"))
    saved_cfg = M1Config.from_dict(saved_cfg_dict)
    expected_sig = _model_arch_signature(cfg)
    saved_sig = _model_arch_signature(saved_cfg)
    if saved_sig != expected_sig:
        raise ValueError(
            f"Checkpoint architecture mismatch in {ckpt_dir}:\n"
            f"  saved   : {saved_sig}\n"
            f"  current : {expected_sig}"
        )

    metadata = json.loads(meta_file.read_text(encoding="utf-8"))
    if tokenizer_meta is not None and metadata.get("tokenizer_metadata"):
        saved_sha = metadata["tokenizer_metadata"].get("tokenizer_sha256")
        cur_sha = tokenizer_meta.get("tokenizer_sha256")
        if saved_sha and cur_sha and saved_sha != cur_sha:
            raise ValueError(
                f"Tokenizer mismatch: checkpoint expects sha256={saved_sha}, got {cur_sha}."
            )
    return metadata


class CheckpointManager:
    """Manages checkpoints/<model>/{latest,best,periodic} with atomic writes."""

    def __init__(
        self,
        cfg: M1Config,
        tokenizer: M1Tokenizer | None = None,
        tokenizer_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.tokenizer_metadata = (
            tokenizer.metadata() if tokenizer is not None else tokenizer_metadata
        )
        self.root = Path(cfg.checkpoint_dir)
        self.latest_dir = self.root / "latest"
        self.best_dir = self.root / "best"
        self.periodic_dir = self.root / "periodic"
        for d in (self.latest_dir, self.best_dir, self.periodic_dir):
            d.mkdir(parents=True, exist_ok=True)

        self.best_val_loss = self._read_existing_best_val_loss()

    def _read_existing_best_val_loss(self) -> float:
        meta_path = self.best_dir / "metadata.json"
        if not meta_path.exists():
            return float("inf")
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            val = meta.get("val_loss")
            return float(val) if val is not None else float("inf")
        except (OSError, ValueError, TypeError):
            return float("inf")

    def _write_checkpoint_dir(
        self,
        target_dir: Path,
        trainer: Trainer,
        val_loss: float | None,
    ) -> Path:
        # Stage in sibling temp dir and atomically replace target_dir when complete.
        stage_dir = target_dir.with_name(f".{target_dir.name}.staging.{os.getpid()}")
        if stage_dir.exists():
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)

        model_state = {k: v.detach().cpu() for k, v in trainer.model.state_dict().items()}
        _atomic_torch_save(model_state, stage_dir / "model_state.pt")

        training_state = {
            "step": trainer.step,
            "tokens_seen": trainer.tokens_seen,
            "best_val_loss": trainer.best_val_loss,
            "optimizer": trainer.optimizer.state_dict(),
            "scheduler": trainer.scheduler.state_dict(),
            "scaler": trainer.scaler.state_dict(),
            "rng_states": _capture_rng_states(),
        }
        _atomic_torch_save(training_state, stage_dir / "training_state.pt")
        _atomic_write_json(self.cfg.to_dict(), stage_dir / "config.json")

        metadata = {
            "step": trainer.step,
            "tokens_seen": trainer.tokens_seen,
            "val_loss": val_loss,
            "best_val_loss": min(self.best_val_loss, trainer.best_val_loss),
            "mode": self.cfg.mode,
            "model_name": self.cfg.model_name,
            "vocab_size": self.cfg.vocab_size,
            "tokenizer_metadata": self.tokenizer_metadata,
            "saved_at_unix": time.time(),
        }
        _atomic_write_json(metadata, stage_dir / "metadata.json")

        if self.tokenizer is not None:
            self.tokenizer.save(stage_dir / "tokenizer")

        backup_dir = target_dir.with_name(f".{target_dir.name}.old.{os.getpid()}")
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        if target_dir.exists():
            os.replace(target_dir, backup_dir)
        os.replace(stage_dir, target_dir)
        if backup_dir.exists():
            shutil.rmtree(backup_dir)
        return target_dir

    def save(
        self,
        trainer: Trainer,
        step: int,
        val_loss: float | None = None,
        save_periodic: bool = True,
    ) -> dict[str, Path]:
        """Save latest, conditional best (never overwrite better), and optional periodic checkpoint."""
        saved: dict[str, Path] = {}
        saved["latest"] = self._write_checkpoint_dir(self.latest_dir, trainer, val_loss)

        if val_loss is not None and val_loss < self.best_val_loss:
            self.best_val_loss = val_loss
            trainer.best_val_loss = min(trainer.best_val_loss, val_loss)
            saved["best"] = self._write_checkpoint_dir(self.best_dir, trainer, val_loss)

        if save_periodic:
            pdir = self.periodic_dir / f"step_{step:06d}"
            saved["periodic"] = self._write_checkpoint_dir(pdir, trainer, val_loss)
            self._prune_periodic()

        return saved

    def _prune_periodic(self) -> None:
        keep = self.cfg.keep_periodic_checkpoints
        if keep <= 0:
            return
        step_dirs = sorted(
            [p for p in self.periodic_dir.iterdir() if p.is_dir() and p.name.startswith("step_")]
        )
        for old in step_dirs[:-keep]:
            shutil.rmtree(old)

    def load_into_trainer(
        self,
        trainer: Trainer,
        ckpt_dir: str | Path | None = None,
        restore_rng: bool = True,
    ) -> dict[str, Any]:
        """Restore full model, optimizer, scheduler, GradScaler, and RNG state into Trainer."""
        target = Path(ckpt_dir) if ckpt_dir is not None else self.latest_dir
        metadata = validate_checkpoint_compatibility(target, self.cfg, self.tokenizer_metadata)

        model_path = target / "model_state.pt"
        train_path = target / "training_state.pt"
        if not model_path.exists() or not train_path.exists():
            raise FileNotFoundError(f"Missing model_state.pt or training_state.pt in {target}")

        model_state = torch.load(model_path, map_location=trainer.device, weights_only=True)
        trainer.model.load_state_dict(model_state)

        train_state = torch.load(train_path, map_location=trainer.device, weights_only=False)
        trainer.optimizer.load_state_dict(train_state["optimizer"])
        trainer.scheduler.load_state_dict(train_state["scheduler"])
        if "scaler" in train_state:
            trainer.scaler.load_state_dict(train_state["scaler"])

        trainer.step = int(train_state["step"])
        trainer.tokens_seen = int(train_state["tokens_seen"])
        trainer.best_val_loss = float(train_state.get("best_val_loss", float("inf")))
        self.best_val_loss = min(self.best_val_loss, trainer.best_val_loss)

        if restore_rng and "rng_states" in train_state:
            _restore_rng_states(train_state["rng_states"])

        print(
            f"[checkpoint] Resumed from {target} at step={trainer.step}, "
            f"tokens_seen={trainer.tokens_seen:,}, best_val_loss={trainer.best_val_loss:.4f}"
        )
        return metadata


def load_model_from_checkpoint(
    ckpt_dir: str | Path,
    device: torch.device | None = None,
) -> tuple[M1Transformer, M1Config, dict[str, Any]]:
    """Safely load M1Transformer + config + metadata for standalone inference/evaluation."""
    target = Path(ckpt_dir)
    cfg_path = target / "config.json"
    meta_path = target / "metadata.json"
    model_path = target / "model_state.pt"
    if not cfg_path.exists() or not model_path.exists():
        raise FileNotFoundError(f"Checkpoint directory {target} is missing config.json or model_state.pt.")

    cfg = M1Config.from_dict(json.loads(cfg_path.read_text(encoding="utf-8")))
    metadata = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    model = M1Transformer(cfg)
    state = torch.load(model_path, map_location=device or torch.device("cpu"), weights_only=True)
    model.load_state_dict(state)
    if device is not None:
        model = model.to(device)
    model.eval()
    return model, cfg, metadata
