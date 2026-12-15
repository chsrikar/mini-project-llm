"""Centralized configuration for the M1 150M-parameter Python Language Model."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class M1Config:
    """Complete architectural, training, checkpointing, and evaluation config for M1."""

    # Execution mode guard: must remain "M1" for the 150M configuration.
    mode: str = "M1"
    model_name: str = "M1"
    seed: int = 42

    # Model architecture (Section 3 specification)
    vocab_size: int = 16384
    hidden_dim: int = 768
    num_layers: int = 22
    num_attention_heads: int = 12
    num_kv_heads: int = 4
    head_dim: int = 64
    intermediate_dim: int = 2048
    context_length: int = 2048
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    attention_bias: bool = False
    mlp_bias: bool = False
    dropout: float = 0.0

    # Initialization
    init_std: float = 0.02
    scale_residual_init: bool = True

    # Optimizer (AdamW)
    learning_rate: float = 6e-4
    min_learning_rate: float = 6e-5
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    adam_eps: float = 1e-8

    # Learning rate schedule
    warmup_steps: int = 200
    max_steps: int = 10000

    # Precision and memory optimization (NVIDIA T4 16GB defaults)
    precision: str = "auto"  # "auto" | "bf16" | "fp16" | "fp32"
    micro_batch_size: int = 2
    gradient_accumulation_steps: int = 16
    grad_clip: float = 1.0
    gradient_checkpointing: bool = True

    # Checkpointing and evaluation intervals
    checkpoint_dir: str = "checkpoints/M1"
    log_dir: str = "logs/M1"
    checkpoint_interval: int = 500
    eval_interval: int = 200
    log_interval: int = 10
    keep_periodic_checkpoints: int = 3

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        if self.hidden_dim != self.num_attention_heads * self.head_dim:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must equal "
                f"num_attention_heads * head_dim ({self.num_attention_heads} * {self.head_dim})."
            )
        if self.num_attention_heads % self.num_kv_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads})."
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE.")
        if self.vocab_size <= 0 or self.num_layers <= 0 or self.context_length <= 0:
            raise ValueError("vocab_size, num_layers, and context_length must be positive.")
        if self.precision not in {"auto", "bf16", "fp16", "fp32"}:
            raise ValueError(f"Unsupported precision '{self.precision}'.")
        if self.micro_batch_size <= 0 or self.gradient_accumulation_steps <= 0:
            raise ValueError("micro_batch_size and gradient_accumulation_steps must be positive.")

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_kv_heads

    @property
    def tokens_per_step(self) -> int:
        return self.micro_batch_size * self.gradient_accumulation_steps * self.context_length

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "M1Config":
        return cls(**data)


def get_m1_config(**overrides: Any) -> M1Config:
    """Return the official 150M M1 configuration with optional explicit overrides."""
    return M1Config(**overrides)
