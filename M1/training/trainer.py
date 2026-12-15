"""Autoregressive training engine for M1."""

from __future__ import annotations

import csv
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import torch

from M1.configs.m1_config import M1Config
from M1.model.transformer import M1Transformer
from M1.training.memory import detect_hardware, get_gpu_memory_stats
from M1.training.optimizer import build_optimizer
from M1.training.precision import (
    autocast_context,
    create_grad_scaler,
    resolve_precision,
    select_device,
)
from M1.training.scheduler import WarmupCosineLRScheduler


class BatchProvider(Protocol):
    """Minimal interface for externally supplied tokenized batches."""

    def __call__(self) -> dict[str, torch.Tensor]:
        ...


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_batch(
    batch: dict[str, torch.Tensor],
    context_length: int,
    vocab_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Validate an externally supplied batch dictionary."""
    if "input_ids" not in batch or "labels" not in batch:
        raise KeyError("Batch must contain 'input_ids' and 'labels' tensors.")

    input_ids = batch["input_ids"]
    labels = batch["labels"]
    attention_mask = batch.get("attention_mask")

    if not isinstance(input_ids, torch.Tensor) or not isinstance(labels, torch.Tensor):
        raise TypeError("'input_ids' and 'labels' must be torch.Tensor instances.")
    if input_ids.ndim != 2 or labels.ndim != 2:
        raise ValueError(
            f"Expected 2D tensors [batch_size, seq_len], got input_ids={tuple(input_ids.shape)}, labels={tuple(labels.shape)}."
        )
    if input_ids.shape != labels.shape:
        raise ValueError(
            f"Shape mismatch: input_ids={tuple(input_ids.shape)} vs labels={tuple(labels.shape)}."
        )
    bsz, seq_len = input_ids.shape
    if bsz <= 0 or seq_len < 2:
        raise ValueError(f"Batch must have batch_size >= 1 and seq_len >= 2, got {tuple(input_ids.shape)}.")
    if seq_len > context_length:
        raise ValueError(
            f"Batch seq_len ({seq_len}) exceeds configured context_length ({context_length})."
        )
    if int(input_ids.min().item()) < 0 or int(input_ids.max().item()) >= vocab_size:
        raise ValueError(f"input_ids values must lie in [0, {vocab_size}).")

    # Labels may contain -100 (ignored prompt/pad tokens) or valid vocab IDs [0, vocab_size).
    non_ignored = labels != -100
    if bool(non_ignored.any()):
        valid_lbls = labels[non_ignored]
        if int(valid_lbls.min().item()) < 0 or int(valid_lbls.max().item()) >= vocab_size:
            raise ValueError(f"Non-ignored labels must lie in [0, {vocab_size}).")
    if not bool((labels[:, 1:] != -100).any()):
        raise ValueError("Batch has zero unmasked target tokens (all shifted labels are -100).")

    if attention_mask is not None:
        if not isinstance(attention_mask, torch.Tensor) or attention_mask.shape != input_ids.shape:
            raise ValueError(
                f"attention_mask must be a Tensor matching input_ids shape {tuple(input_ids.shape)}."
            )

    return input_ids.long(), labels.long(), attention_mask


@dataclass
class StepMetrics:
    step: int
    train_loss: float
    lr: float
    grad_norm: float
    tokens_per_sec: float
    tokens_seen: int
    gpu_mem_mb: float
    val_loss: float | None = None
    perplexity: float | None = None


class Trainer:
    """Complete PyTorch training engine supporting mixed precision, grad accum, and resume."""

    def __init__(
        self,
        cfg: M1Config,
        model: M1Transformer,
        train_provider: BatchProvider,
        val_provider: BatchProvider | None = None,
        device: torch.device | None = None,
        checkpoint_hook: Callable[["Trainer", int, float | None], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.device = device or select_device()
        self.model = model.to(self.device)
        self.model.set_gradient_checkpointing(cfg.gradient_checkpointing)

        self.train_provider = train_provider
        self.val_provider = val_provider
        self.checkpoint_hook = checkpoint_hook

        self.precision_mode, self.amp_dtype = resolve_precision(cfg.precision, self.device)
        self.scaler = create_grad_scaler(self.precision_mode, self.device)
        self.optimizer = build_optimizer(self.model, cfg, device=self.device)
        self.scheduler = WarmupCosineLRScheduler(
            optimizer=self.optimizer,
            peak_lr=cfg.learning_rate,
            min_lr=cfg.min_learning_rate,
            warmup_steps=cfg.warmup_steps,
            max_steps=cfg.max_steps,
        )

        self.step = 0
        self.tokens_seen = 0
        self.best_val_loss = float("inf")
        self.history: list[StepMetrics] = []

        self.log_dir = Path(cfg.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.csv_path = self.log_dir / "metrics.csv"
        self.jsonl_path = self.log_dir / "metrics.jsonl"

    def _count_valid_tokens(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None,
    ) -> int:
        if attention_mask is not None:
            return int(attention_mask.sum().item())
        return int(input_ids.numel())

    @torch.no_grad()
    def evaluate(self, num_batches: int = 4) -> tuple[float, float]:
        if self.val_provider is None:
            raise ValueError("Cannot evaluate without a val_provider.")
        was_training = self.model.training
        self.model.eval()
        losses: list[float] = []
        for _ in range(num_batches):
            batch = self.val_provider()
            input_ids, labels, mask = validate_batch(
                batch, self.cfg.context_length, self.cfg.vocab_size
            )
            input_ids = input_ids.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            if mask is not None:
                mask = mask.to(self.device, non_blocking=True)
            with autocast_context(self.device, self.amp_dtype):
                out = self.model(input_ids, attention_mask=mask, labels=labels)
            assert out.loss is not None
            if not torch.isfinite(out.loss):
                raise FloatingPointError("Encountered non-finite validation loss.")
            losses.append(float(out.loss.item()))

        if was_training:
            self.model.train()

        avg_loss = sum(losses) / max(1, len(losses))
        ppl = math.exp(min(avg_loss, 20.0))
        return avg_loss, ppl

    def train_step(self) -> StepMetrics:
        """Execute one full optimizer step across gradient_accumulation_steps micro-batches."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        t0 = time.perf_counter()
        accum_steps = self.cfg.gradient_accumulation_steps
        accum_loss = 0.0
        step_tokens = 0

        for _ in range(accum_steps):
            batch = self.train_provider()
            input_ids, labels, mask = validate_batch(
                batch, self.cfg.context_length, self.cfg.vocab_size
            )
            step_tokens += self._count_valid_tokens(input_ids, mask)

            input_ids = input_ids.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)
            if mask is not None:
                mask = mask.to(self.device, non_blocking=True)

            with autocast_context(self.device, self.amp_dtype):
                out = self.model(input_ids, attention_mask=mask, labels=labels)
                loss = out.loss
                assert loss is not None

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite training loss at step {self.step + 1}: {loss.item()}")

            scaled_loss = loss / float(accum_steps)
            self.scaler.scale(scaled_loss).backward()
            accum_loss += float(loss.detach().item()) / float(accum_steps)

        self.scaler.unscale_(self.optimizer)
        grad_norm_t = torch.nn.utils.clip_grad_norm_(
            self.model.unique_parameters(),
            max_norm=self.cfg.grad_clip,
        )
        grad_norm = float(grad_norm_t.item())
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"Non-finite gradient norm at step {self.step + 1}: {grad_norm}")

        scale_before = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.optimizer.zero_grad(set_to_none=True)

        if not self.scaler.is_enabled() or self.scaler.get_scale() >= scale_before:
            self.scheduler.step()

        self.step += 1
        self.tokens_seen += step_tokens
        dt = max(time.perf_counter() - t0, 1e-9)
        tok_s = float(step_tokens) / dt
        mem = get_gpu_memory_stats(self.device)
        lr = self.scheduler.get_last_lr()[0]

        metrics = StepMetrics(
            step=self.step,
            train_loss=accum_loss,
            lr=lr,
            grad_norm=grad_norm,
            tokens_per_sec=tok_s,
            tokens_seen=self.tokens_seen,
            gpu_mem_mb=mem["max_allocated_mb"],
        )
        return metrics

    def _append_log(self, m: StepMetrics) -> None:
        write_header = not self.csv_path.exists()
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(
                    [
                        "step",
                        "train_loss",
                        "val_loss",
                        "perplexity",
                        "lr",
                        "grad_norm",
                        "tokens_per_sec",
                        "tokens_seen",
                        "gpu_mem_mb",
                    ]
                )
            writer.writerow(
                [
                    m.step,
                    f"{m.train_loss:.6f}",
                    "" if m.val_loss is None else f"{m.val_loss:.6f}",
                    "" if m.perplexity is None else f"{m.perplexity:.4f}",
                    f"{m.lr:.8e}",
                    f"{m.grad_norm:.6f}",
                    f"{m.tokens_per_sec:.2f}",
                    m.tokens_seen,
                    f"{m.gpu_mem_mb:.2f}",
                ]
            )
        with open(self.jsonl_path, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(m.__dict__) + "\n")

    def train(
        self,
        max_steps: int | None = None,
        eval_batches: int = 4,
    ) -> list[StepMetrics]:
        """Run training loop up to `max_steps` (default cfg.max_steps)."""
        target_steps = max_steps if max_steps is not None else self.cfg.max_steps
        specs = detect_hardware(self.device)
        print(
            f"[trainer] mode={self.cfg.mode} | device={specs.device_name} | "
            f"precision={self.precision_mode} | grad_ckpt={self.cfg.gradient_checkpointing} | "
            f"start_step={self.step} -> target_steps={target_steps}"
        )

        while self.step < target_steps:
            metrics = self.train_step()

            if self.val_provider is not None and (
                metrics.step % self.cfg.eval_interval == 0 or metrics.step == target_steps
            ):
                val_loss, ppl = self.evaluate(num_batches=eval_batches)
                metrics.val_loss = val_loss
                metrics.perplexity = ppl
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss

            self.history.append(metrics)

            if (
                metrics.step % self.cfg.log_interval == 0
                or metrics.val_loss is not None
                or metrics.step == target_steps
            ):
                self._append_log(metrics)
                val_str = f" | val_loss={metrics.val_loss:.4f} ppl={metrics.perplexity:.2f}" if metrics.val_loss is not None else ""
                print(
                    f"[step {metrics.step:>5d}/{target_steps}] "
                    f"loss={metrics.train_loss:.4f}{val_str} | "
                    f"lr={metrics.lr:.2e} | gnorm={metrics.grad_norm:.3f} | "
                    f"tok/s={metrics.tokens_per_sec:,.0f} | mem={metrics.gpu_mem_mb:.1f}MB"
                )

            if self.checkpoint_hook is not None and (
                metrics.step % self.cfg.checkpoint_interval == 0 or metrics.step == target_steps
            ):
                self.checkpoint_hook(self, metrics.step, metrics.val_loss)

        return self.history
