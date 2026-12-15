"""Training engine, composite losses, adaptive weighting, optimization, and checkpointing."""

from monsoon_pinn.training.adaptive_loss import (
    FixedLossWeighter,
    GradNormLossWeighter,
    UncertaintyLossWeighter,
    compute_gradient_norms,
)
from monsoon_pinn.training.checkpoint import CHECKPOINT_SCHEMA_VERSION, load_checkpoint, save_checkpoint
from monsoon_pinn.training.early_stopping import EarlyStopping
from monsoon_pinn.training.losses import CompositeObjectiveLoss, LossRegistry
from monsoon_pinn.training.optimizer import build_optimizer
from monsoon_pinn.training.scheduler import build_scheduler
from monsoon_pinn.training.trainer import MissingObservationsError, MonsoonTrainer

__all__ = [
    "LossRegistry",
    "CompositeObjectiveLoss",
    "FixedLossWeighter",
    "UncertaintyLossWeighter",
    "GradNormLossWeighter",
    "compute_gradient_norms",
    "build_optimizer",
    "build_scheduler",
    "save_checkpoint",
    "load_checkpoint",
    "CHECKPOINT_SCHEMA_VERSION",
    "EarlyStopping",
    "MonsoonTrainer",
    "MissingObservationsError",
]
