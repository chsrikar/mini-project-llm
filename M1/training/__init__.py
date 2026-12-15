"""Training infrastructure package for M1."""

from M1.training.checkpoint import (
    CheckpointManager,
    load_model_from_checkpoint,
    validate_checkpoint_compatibility,
)
from M1.training.memory import (
    HardwareSpecs,
    detect_hardware,
    estimate_memory_breakdown_gb,
    get_gpu_memory_stats,
    profile_training_step_memory,
    recommend_t4_settings,
)
from M1.training.optimizer import build_optimizer
from M1.training.precision import (
    autocast_context,
    create_grad_scaler,
    resolve_precision,
    select_device,
)
from M1.training.scheduler import WarmupCosineLRScheduler
from M1.training.trainer import BatchProvider, StepMetrics, Trainer, set_seed, validate_batch

__all__ = [
    "BatchProvider",
    "CheckpointManager",
    "HardwareSpecs",
    "StepMetrics",
    "Trainer",
    "WarmupCosineLRScheduler",
    "autocast_context",
    "build_optimizer",
    "create_grad_scaler",
    "detect_hardware",
    "estimate_memory_breakdown_gb",
    "get_gpu_memory_stats",
    "load_model_from_checkpoint",
    "profile_training_step_memory",
    "recommend_t4_settings",
    "resolve_precision",
    "select_device",
    "set_seed",
    "validate_batch",
    "validate_checkpoint_compatibility",
]
