"""Dedicated per-layer Key-Value cache for M1 autoregressive generation."""

from __future__ import annotations

import torch


class KVCache:
    """Stores K and V tensors of shape (B, num_kv_heads, T, head_dim) per layer."""

    def __init__(self, num_layers: int) -> None:
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}.")
        self.num_layers = num_layers
        self.keys: list[torch.Tensor | None] = [None] * num_layers
        self.values: list[torch.Tensor | None] = [None] * num_layers

    def layer_seq_len(self, layer_idx: int) -> int:
        k = self.keys[layer_idx]
        return 0 if k is None else int(k.shape[2])

    @property
    def seq_len(self) -> int:
        k_last = self.keys[-1]
        return 0 if k_last is None else int(k_last.shape[2])

    def update(
        self,
        layer_idx: int,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not (0 <= layer_idx < self.num_layers):
            raise IndexError(f"layer_idx {layer_idx} out of range [0, {self.num_layers}).")
        prev_k = self.keys[layer_idx]
        prev_v = self.values[layer_idx]
        if prev_k is None or prev_v is None:
            new_k, new_v = key, value
        else:
            new_k = torch.cat((prev_k, key), dim=2)
            new_v = torch.cat((prev_v, value), dim=2)
        self.keys[layer_idx] = new_k
        self.values[layer_idx] = new_v
        return new_k, new_v

    def reset(self) -> None:
        for i in range(self.num_layers):
            self.keys[i] = None
            self.values[i] = None

    def memory_bytes(self) -> int:
        total = 0
        for k, v in zip(self.keys, self.values):
            if k is not None:
                total += k.numel() * k.element_size()
            if v is not None:
                total += v.numel() * v.element_size()
        return total
