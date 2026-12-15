"""Perplexity, throughput, and memory measurement utilities for M1."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F

from M1.model.transformer import M1Transformer
from M1.training.memory import get_gpu_memory_stats
from M1.training.precision import autocast_context, resolve_precision


@dataclass
class PerplexityResult:
    val_loss: float
    perplexity: float
    total_tokens: int
    elapsed_sec: float
    tokens_per_sec: float
    gpu_mem_mb: float


@torch.no_grad()
def compute_perplexity(
    model: M1Transformer,
    batches: Iterable[dict[str, torch.Tensor]],
    device: torch.device | None = None,
    precision: str = "auto",
) -> PerplexityResult:
    """Compute exact token-weighted validation loss and perplexity over supplied batches."""
    target_device = device or model.tok_embeddings.weight.device
    _, amp_dtype = resolve_precision(precision, target_device)

    was_training = model.training
    model.eval()
    if target_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(target_device)

    total_nll = 0.0
    total_tokens = 0
    t0 = time.perf_counter()

    for batch in batches:
        input_ids = batch["input_ids"].long().to(target_device)
        labels = batch["labels"].long().to(target_device)
        mask = batch.get("attention_mask")
        if mask is not None:
            mask = mask.to(target_device)

        with autocast_context(target_device, amp_dtype):
            out = model(input_ids, attention_mask=mask, labels=None)

        shift_logits = out.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        if mask is not None and mask.ndim == 2:
            shift_labels = shift_labels.masked_fill(mask[:, 1:] == 0, -100)

        valid_mask = shift_labels != -100
        n_valid = int(valid_mask.sum().item())
        if n_valid == 0:
            continue

        loss_sum = F.cross_entropy(
            shift_logits.view(-1, model.cfg.vocab_size).float(),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="sum",
        )
        total_nll += float(loss_sum.item())
        total_tokens += n_valid

    elapsed = max(time.perf_counter() - t0, 1e-9)
    if was_training:
        model.train()

    if total_tokens == 0:
        raise ValueError("No valid target tokens found in evaluation batches.")

    avg_loss = total_nll / float(total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    mem = get_gpu_memory_stats(target_device)
    return PerplexityResult(
        val_loss=avg_loss,
        perplexity=ppl,
        total_tokens=total_tokens,
        elapsed_sec=elapsed,
        tokens_per_sec=float(total_tokens) / elapsed,
        gpu_mem_mb=mem["max_allocated_mb"],
    )
