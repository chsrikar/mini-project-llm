"""Tiny DEBUG configuration for rapid CPU/GPU verification (strictly separate from M1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from M1.configs.m1_config import M1Config


@dataclass
class DebugConfig(M1Config):
    """Tiny architecture for fast unit tests and smoke runs. Never reported as M1."""

    mode: str = "DEBUG"
    model_name: str = "M1-DEBUG"
    vocab_size: int = 512
    hidden_dim: int = 128
    num_layers: int = 2
    num_attention_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 32
    intermediate_dim: int = 256
    context_length: int = 128
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True

    learning_rate: float = 1e-3
    min_learning_rate: float = 1e-4
    warmup_steps: int = 5
    max_steps: int = 50
    precision: str = "fp32"
    micro_batch_size: int = 2
    gradient_accumulation_steps: int = 2
    gradient_checkpointing: bool = False

    checkpoint_dir: str = "checkpoints/DEBUG"
    log_dir: str = "logs/DEBUG"
    checkpoint_interval: int = 25
    eval_interval: int = 10
    log_interval: int = 5


def get_debug_config(**overrides: Any) -> DebugConfig:
    """Return a tiny debug configuration for testing."""
    return DebugConfig(**overrides)
