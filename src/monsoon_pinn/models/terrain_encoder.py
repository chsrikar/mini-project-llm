"""Component C: Terrain encoder for Western Ghats orographic features."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def _make_norm(norm_type: str, num_channels: int, num_groups: int) -> nn.Module:
    if norm_type == "group":
        groups = min(num_groups, num_channels)
        while num_channels % groups != 0 and groups > 1:
            groups -= 1
        return nn.GroupNorm(groups, num_channels)
    if norm_type == "batch":
        return nn.BatchNorm2d(num_channels)
    if norm_type == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported normalization type: '{norm_type}'.")


class TerrainEncoder(nn.Module):
    """Dedicated 2D CNN branch extracting spatially aligned Western Ghats terrain features.

    Inputs:
        terrain: [B, C_terrain, H, W] (elevation, slope, aspect)
        coordinates: Optional [B, 2, H, W] (latitude, longitude)
    """

    def __init__(
        self,
        in_terrain_channels: int = 3,
        include_coordinates: bool = True,
        hidden_channels: Sequence[int] = (16, 32, 64),
        kernel_size: int = 3,
        norm: str = "group",
        num_groups: int = 4,
        activation: str = "gelu",
    ) -> None:
        super().__init__()
        self.include_coordinates = include_coordinates
        in_c = in_terrain_channels + (2 if include_coordinates else 0)
        act_cls = nn.GELU if activation.lower() == "gelu" else nn.SiLU
        padding = kernel_size // 2

        layers = []
        prev_c = in_c
        for out_c in hidden_channels:
            layers.extend(
                [
                    nn.Conv2d(prev_c, out_c, kernel_size=kernel_size, padding=padding),
                    _make_norm(norm, out_c, num_groups),
                    act_cls(),
                ]
            )
            prev_c = out_c

        self.net = nn.Sequential(*layers)
        self.out_channels = int(hidden_channels[-1])

    def forward(
        self,
        terrain: torch.Tensor,
        coordinates: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode terrain (+ optional coordinates) into [B, out_channels, H, W]."""
        if self.include_coordinates:
            if coordinates is None:
                raise ValueError("TerrainEncoder configured with include_coordinates=True requires 'coordinates'.")
            # Normalize coordinate scale softly around Kerala domain center so gradients remain balanced
            x = torch.cat([terrain, coordinates], dim=1)
        else:
            x = terrain
        return self.net(x)
