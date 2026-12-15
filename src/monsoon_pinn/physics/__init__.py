"""Differentiable physics-informed residual modules for MONSOON-PINN."""

from monsoon_pinn.physics.continuity import AtmosphericContinuityPhysics
from monsoon_pinn.physics.moisture_transport import (
    MoistureTransportPhysics,
    PhysicsTermOutput,
    compute_grid_spacing_tensors,
    masked_mean,
    spatial_gradient_2d,
)
from monsoon_pinn.physics.orographic_lifting import OrographicLiftingPhysics
from monsoon_pinn.physics.physics_loss import PhysicsEvaluationBundle, PhysicsLossEvaluator
from monsoon_pinn.physics.precipitation_constraints import PrecipitationConstraintsPhysics
from monsoon_pinn.physics.thermodynamics import ThermodynamicsPhysics

__all__ = [
    "PhysicsTermOutput",
    "PhysicsEvaluationBundle",
    "PhysicsLossEvaluator",
    "MoistureTransportPhysics",
    "AtmosphericContinuityPhysics",
    "OrographicLiftingPhysics",
    "ThermodynamicsPhysics",
    "PrecipitationConstraintsPhysics",
    "compute_grid_spacing_tensors",
    "spatial_gradient_2d",
    "masked_mean",
]
