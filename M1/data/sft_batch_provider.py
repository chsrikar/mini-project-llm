"""Batch providers for M1 pretraining and prompt-masked Supervised Fine-Tuning (SFT)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch


IGNORE_INDEX = -100


class PretrainBatchProvider:
    """Provides random packed [batch_size, seq_len] chunks from a 1D .npy or .pt token array."""

    def __init__(
        self,
        tokens: torch.Tensor,
        batch_size: int,
        seq_len: int,
        seed: int = 42,
    ) -> None:
        if tokens.ndim != 1 or tokens.numel() <= seq_len:
            raise ValueError(
                f"Expected 1D token array longer than seq_len ({seq_len}), got shape {tuple(tokens.shape)}."
            )
        self.tokens = tokens.long()
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.rng = torch.Generator().manual_seed(seed)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        batch_size: int,
        seq_len: int,
        seed: int = 42,
    ) -> "PretrainBatchProvider":
        p = Path(path)
        if p.suffix == ".npy":
            arr = np.load(p, mmap_mode="r")
            tokens = torch.from_numpy(np.asarray(arr, dtype=np.int64))
        elif p.suffix == ".pt":
            obj = torch.load(p, map_location="cpu", weights_only=True)
            if not isinstance(obj, torch.Tensor):
                raise TypeError(f"Expected Tensor in {p}, got {type(obj)}.")
            tokens = obj.long()
        else:
            raise ValueError(f"Unsupported pretrain token file '{p.suffix}'; expected .npy or .pt.")
        return cls(tokens=tokens, batch_size=batch_size, seq_len=seq_len, seed=seed)

    def __call__(self) -> dict[str, torch.Tensor]:
        max_start = self.tokens.numel() - self.seq_len
        starts = torch.randint(0, max_start, (self.batch_size,), generator=self.rng)
        batch = torch.stack([self.tokens[s : s + self.seq_len] for s in starts])
        return {"input_ids": batch, "labels": batch}


class SFTBatchProvider:
    """Provides shuffled batches with prompt/padding tokens masked as -100 in labels."""

    def __init__(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        batch_size: int = 1,
        seed: int = 42,
        shuffle: bool = True,
    ) -> None:
        if input_ids.ndim != 2 or labels.ndim != 2 or input_ids.shape != labels.shape:
            raise ValueError(
                f"Expected matching 2D tensors, got input_ids={tuple(input_ids.shape)}, labels={tuple(labels.shape)}."
            )
        if input_ids.shape[0] == 0:
            raise ValueError("SFT dataset cannot be empty.")

        # Filter out any degenerate rows where every shifted label is -100.
        valid_rows = (labels[:, 1:] != IGNORE_INDEX).any(dim=1)
        if not bool(valid_rows.any()):
            raise ValueError("SFT dataset has no examples with unmasked response tokens.")

        self.input_ids = input_ids[valid_rows].long()
        self.labels = labels[valid_rows].long()
        if attention_mask is not None:
            self.attention_mask: torch.Tensor | None = attention_mask[valid_rows].long()
        else:
            self.attention_mask = None

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = torch.Generator().manual_seed(seed)
        self._order = self._make_order()
        self._cursor = 0

    def _make_order(self) -> torch.Tensor:
        n = int(self.input_ids.shape[0])
        if self.shuffle:
            return torch.randperm(n, generator=self.rng)
        return torch.arange(n, dtype=torch.long)

    @property
    def num_sequences(self) -> int:
        return int(self.input_ids.shape[0])

    @classmethod
    def from_pt(
        cls,
        path: str | Path,
        batch_size: int,
        seed: int = 42,
        shuffle: bool = True,
    ) -> "SFTBatchProvider":
        payload: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            input_ids=payload["input_ids"],
            labels=payload["labels"],
            attention_mask=payload.get("attention_mask"),
            batch_size=batch_size,
            seed=seed,
            shuffle=shuffle,
        )

    def __call__(self) -> dict[str, torch.Tensor]:
        indices: list[int] = []
        n = self.num_sequences
        while len(indices) < self.batch_size:
            if self._cursor >= n:
                self._order = self._make_order()
                self._cursor = 0
            take = min(self.batch_size - len(indices), n - self._cursor)
            indices.extend(self._order[self._cursor : self._cursor + take].tolist())
            self._cursor += take

        idx_t = torch.tensor(indices, dtype=torch.long)
        batch: dict[str, torch.Tensor] = {
            "input_ids": self.input_ids[idx_t],
            "labels": self.labels[idx_t],
        }
        if self.attention_mask is not None:
            batch["attention_mask"] = self.attention_mask[idx_t]
        return batch
