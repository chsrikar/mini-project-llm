"""Sampling utilities for M1 autoregressive generation."""

from __future__ import annotations

from typing import Sequence

import torch


def apply_repetition_penalty(
    logits: torch.Tensor,
    token_ids: Sequence[int] | torch.Tensor,
    penalty: float,
) -> torch.Tensor:
    """Apply HuggingFace/CTRL-style repetition penalty to 1D logits [vocab_size]."""
    if penalty == 1.0:
        return logits
    if penalty <= 0.0:
        raise ValueError(f"repetition_penalty must be > 0, got {penalty}.")
    if isinstance(token_ids, torch.Tensor):
        unique_ids = torch.unique(token_ids.reshape(-1)).tolist()
    else:
        unique_ids = list(set(int(t) for t in token_ids))
    if not unique_ids:
        return logits

    out = logits.clone()
    idx = torch.tensor(unique_ids, device=out.device, dtype=torch.long)
    selected = out[idx]
    out[idx] = torch.where(selected < 0, selected * penalty, selected / penalty)
    return out


def top_k_filter(logits: torch.Tensor, top_k: int) -> torch.Tensor:
    """Mask logits outside the top-k highest values with -inf."""
    if top_k <= 0 or top_k >= logits.shape[-1]:
        return logits
    values, _ = torch.topk(logits, top_k)
    cutoff = values[..., -1, None]
    return logits.masked_fill(logits < cutoff, float("-inf"))


def top_p_filter(logits: torch.Tensor, top_p: float) -> torch.Tensor:
    """Nucleus filtering keeping the smallest token set with cumulative prob >= top_p."""
    if top_p >= 1.0:
        return logits
    if top_p <= 0.0:
        raise ValueError(f"top_p must be in (0, 1], got {top_p}.")
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    sorted_probs = torch.softmax(sorted_logits.float(), dim=-1)
    cum_probs = torch.cumsum(sorted_probs, dim=-1)

    remove_mask = cum_probs > top_p
    # Keep the first token that pushes cumulative prob over top_p, and always keep top-1.
    remove_mask[..., 1:] = remove_mask[..., :-1].clone()
    remove_mask[..., 0] = False

    filtered = sorted_logits.masked_fill(remove_mask, float("-inf"))
    out = torch.full_like(logits, float("-inf"))
    out.scatter_(-1, sorted_indices, filtered)
    return out


def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    generated_ids: Sequence[int] | torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Select next token ID from 1D [vocab_size] logits."""
    if logits.ndim != 1:
        raise ValueError(f"Expected 1D logits [vocab_size], got {tuple(logits.shape)}.")

    work = logits.float()
    if repetition_penalty != 1.0 and generated_ids is not None:
        work = apply_repetition_penalty(work, generated_ids, repetition_penalty)

    if temperature <= 0.0:
        return int(torch.argmax(work, dim=-1).item())

    work = work / float(temperature)
    if top_k > 0:
        work = top_k_filter(work, top_k)
    if top_p < 1.0:
        work = top_p_filter(work, top_p)

    probs = torch.softmax(work, dim=-1)
    next_id = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(next_id.item())
