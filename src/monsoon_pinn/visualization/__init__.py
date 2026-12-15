"""Visualization utilities for rainfall maps, errors, predictions, and physics diagnostics."""

from monsoon_pinn.visualization.error_maps import plot_spatial_error_map
from monsoon_pinn.visualization.physics_diagnostics import plot_loss_trajectories, plot_physics_residual_map
from monsoon_pinn.visualization.prediction_plots import plot_prediction_timeseries
from monsoon_pinn.visualization.rainfall_maps import plot_rainfall_map

__all__ = [
    "plot_rainfall_map",
    "plot_prediction_timeseries",
    "plot_spatial_error_map",
    "plot_physics_residual_map",
    "plot_loss_trajectories",
]
