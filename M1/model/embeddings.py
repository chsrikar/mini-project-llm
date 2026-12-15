"""Token Embeddings module for M1."""

from __future__ import annotations

import torch
import torch.nn as nn


class TokenEmbeddings(nn.Module):
    """Lookup table mapping token IDs to hidden vectors with explicit initialization."""

    def __init__(self, vocab_size: int, hidden_dim: int, init_std: float = 0.02) -> None:
        super().__init__()
        if vocab_size <= 0 or hidden_dim <= 0:
            raise ValueError("vocab_size and hidden_dim must be positive.")
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.init_std = init_std
        self.embedding = nn.Embedding(vocab_size, hidden_dim)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.embedding.weight, mean=0.0, std=self.init_std)

    @property
    def weight(self) -> torch.Tensor:
        return self.embedding.weight

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if input_ids.dtype != torch.long:
            input_ids = input_ids.long()
        return self.embedding(input_ids)
