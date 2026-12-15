"""Components A & B: Atmospheric spatial residual encoder and replaceable temporal encoder."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn

from monsoon_pinn.models.baseline_conv_lstm import ConvLSTM
from monsoon_pinn.models.terrain_encoder import _make_norm


class ResidualConvBlock2d(nn.Module):
    """2D residual convolutional block with GroupNorm/BatchNorm and GELU."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        norm: str = "group",
        num_groups: int = 8,
        activation: str = "gelu",
        dropout: float = 0.0,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.use_residual = use_residual
        padding = kernel_size // 2
        act_cls = nn.GELU if activation.lower() == "gelu" else nn.SiLU

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.norm1 = _make_norm(norm, out_channels, num_groups)
        self.act = act_cls()
        self.drop = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size, padding=padding)
        self.norm2 = _make_norm(norm, out_channels, num_groups)

        if use_residual and in_channels != out_channels:
            self.shortcut: nn.Module = nn.Conv2d(in_channels, out_channels, kernel_size=1)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x) if self.use_residual else 0.0
        out = self.act(self.norm1(self.conv1(x)))
        out = self.drop(out)
        out = self.norm2(self.conv2(out))
        if self.use_residual:
            out = out + residual
        return self.act(out)


class AtmosphericEncoder(nn.Module):
    """Component A: Spatial atmospheric feature extractor applied per time step.

    Uses per-channel affine normalization (BatchNorm/GroupNorm) without assuming
    atmospheric channels share identical statistical distributions.
    """

    def __init__(
        self,
        in_channels: int = 6,
        hidden_channels: Sequence[int] = (32, 64, 64),
        kernel_size: int = 3,
        norm: str = "group",
        num_groups: int = 8,
        activation: str = "gelu",
        dropout: float = 0.1,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        # Channel-wise learnable input scaling so heterogeneous variables (u, v, q, T, RH, P) stay decoupled
        self.channel_norm = nn.GroupNorm(num_groups=in_channels, num_channels=in_channels)

        blocks = []
        prev_c = in_channels
        for out_c in hidden_channels:
            blocks.append(
                ResidualConvBlock2d(
                    in_channels=prev_c,
                    out_channels=out_c,
                    kernel_size=kernel_size,
                    norm=norm,
                    num_groups=num_groups,
                    activation=activation,
                    dropout=dropout,
                    use_residual=use_residual,
                )
            )
            prev_c = out_c
        self.blocks = nn.Sequential(*blocks)
        self.out_channels = int(hidden_channels[-1])

    def forward(self, atmosphere: torch.Tensor) -> torch.Tensor:
        """Encode [B, T, C_atm, H, W] -> [B, T, C_out, H, W]."""
        if atmosphere.ndim != 5:
            raise ValueError(f"Expected 5D atmosphere tensor [B, T, C, H, W], got {tuple(atmosphere.shape)}.")
        b, t, c, h, w = atmosphere.shape
        x = atmosphere.reshape(b * t, c, h, w)
        x = self.channel_norm(x)
        feat = self.blocks(x)
        return feat.reshape(b, t, self.out_channels, h, w)


class TemporalAttentionBlock(nn.Module):
    """Replaceable temporal self-attention module operating along the time axis per grid cell."""

    def __init__(self, channels: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        heads = num_heads if channels % num_heads == 0 else 1
        self.attn = nn.MultiheadAttention(embed_dim=channels, num_heads=heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(channels)
        self.ffn = nn.Sequential(
            nn.Linear(channels, channels * 2),
            nn.GELU(),
            nn.Linear(channels * 2, channels),
        )
        self.norm2 = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, C, H, W] -> [B*H*W, T, C]
        b, t, c, h, w = x.shape
        seq = x.permute(0, 3, 4, 1, 2).reshape(b * h * w, t, c)
        attn_out, _ = self.attn(seq, seq, seq)
        seq = self.norm1(seq + attn_out)
        seq = self.norm2(seq + self.ffn(seq))
        # Return last step representation [B, C, H, W]
        return seq[:, -1, :].reshape(b, h, w, c).permute(0, 3, 1, 2)


class TemporalEncoder(nn.Module):
    """Component B: Replaceable temporal dynamics encoder ('conv_lstm', 'cnn3d', 'temporal_attention')."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int = 64,
        encoder_type: str = "conv_lstm",
        num_layers: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder_type = encoder_type.lower().strip()
        self.out_channels = hidden_channels

        if self.encoder_type == "conv_lstm":
            self.impl: nn.Module = ConvLSTM(
                input_channels=in_channels,
                hidden_channels=hidden_channels,
                num_layers=num_layers,
                kernel_size=kernel_size,
                dropout=dropout,
            )
        elif self.encoder_type == "cnn3d":
            pad = kernel_size // 2
            self.impl = nn.Sequential(
                nn.Conv3d(in_channels, hidden_channels, kernel_size=(3, kernel_size, kernel_size), padding=(1, pad, pad)),
                nn.GroupNorm(min(8, hidden_channels), hidden_channels),
                nn.GELU(),
                nn.Conv3d(hidden_channels, hidden_channels, kernel_size=(3, kernel_size, kernel_size), padding=(1, pad, pad)),
                nn.GroupNorm(min(8, hidden_channels), hidden_channels),
                nn.GELU(),
            )
        elif self.encoder_type == "temporal_attention":
            self.proj = nn.Conv2d(in_channels, hidden_channels, kernel_size=1) if in_channels != hidden_channels else nn.Identity()
            self.impl = TemporalAttentionBlock(channels=hidden_channels, num_heads=4, dropout=dropout)
        else:
            raise ValueError(
                f"Unsupported temporal encoder type '{encoder_type}'. "
                "Supported: 'conv_lstm', 'cnn3d', 'temporal_attention'."
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode [B, T, C, H, W] -> [B, out_channels, H, W]."""
        if self.encoder_type == "conv_lstm":
            _, last_hidden = self.impl(x)
            return last_hidden
        if self.encoder_type == "cnn3d":
            # [B, T, C, H, W] -> [B, C, T, H, W]
            x_3d = x.permute(0, 2, 1, 3, 4)
            out_3d = self.impl(x_3d)
            return out_3d[:, :, -1, :, :]
        # temporal_attention
        b, t, c, h, w = x.shape
        x_proj = self.proj(x.reshape(b * t, c, h, w)).reshape(b, t, self.out_channels, h, w)
        return self.impl(x_proj)
