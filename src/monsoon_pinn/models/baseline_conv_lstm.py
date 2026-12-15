"""ConvLSTM cells, multi-layer ConvLSTM module, and data-driven ConvLSTM baseline (Experiment E2)."""

from __future__ import annotations

from typing import Dict, List, Mapping, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvLSTMCell(nn.Module):
    """Single 2D Convolutional LSTM cell preserving spatial grid structure."""

    def __init__(self, input_channels: int, hidden_channels: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.input_channels = input_channels
        self.hidden_channels = hidden_channels
        padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels=input_channels + hidden_channels,
            out_channels=4 * hidden_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=True,
        )

    def forward(
        self,
        x: torch.Tensor,
        state: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h_cur, c_cur = state
        combined = torch.cat([x, h_cur], dim=1)
        gates = self.conv(combined)
        cc_i, cc_f, cc_o, cc_g = torch.chunk(gates, 4, dim=1)
        i = torch.sigmoid(cc_i)
        f = torch.sigmoid(cc_f)
        o = torch.sigmoid(cc_o)
        g = torch.tanh(cc_g)
        c_next = f * c_cur + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

    def init_hidden(self, batch_size: int, height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        h0 = torch.zeros(batch_size, self.hidden_channels, height, width, device=device, dtype=dtype)
        c0 = torch.zeros(batch_size, self.hidden_channels, height, width, device=device, dtype=dtype)
        return h0, c0


class ConvLSTM(nn.Module):
    """Multi-layer 2D ConvLSTM over spatiotemporal sequences [B, T, C, H, W]."""

    def __init__(
        self,
        input_channels: int,
        hidden_channels: int,
        num_layers: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_layers = num_layers
        self.hidden_channels = hidden_channels
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        cells: List[ConvLSTMCell] = []
        for layer_idx in range(num_layers):
            in_c = input_channels if layer_idx == 0 else hidden_channels
            cells.append(ConvLSTMCell(in_c, hidden_channels, kernel_size=kernel_size))
        self.cells = nn.ModuleList(cells)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Process [B, T, C, H, W] and return (all_steps [B, T, C_h, H, W], last_step [B, C_h, H, W])."""
        b, t, _, h, w = x.shape
        layer_input = x
        for layer_idx, cell in enumerate(self.cells):
            h_state, c_state = cell.init_hidden(b, h, w, x.device, x.dtype)
            outputs: List[torch.Tensor] = []
            for step in range(t):
                h_state, c_state = cell(layer_input[:, step], (h_state, c_state))
                outputs.append(h_state)
            layer_output = torch.stack(outputs, dim=1)
            if layer_idx < self.num_layers - 1:
                # Apply spatial dropout across time
                b_o, t_o, c_o, h_o, w_o = layer_output.shape
                layer_output = self.dropout(layer_output.reshape(b_o * t_o, c_o, h_o, w_o)).reshape(
                    b_o, t_o, c_o, h_o, w_o
                )
            layer_input = layer_output
        return layer_input, layer_input[:, -1]


class BaselineConvLSTM(nn.Module):
    """Purely data-driven ConvLSTM baseline (Experiment E2, no terrain or physics)."""

    def __init__(
        self,
        in_atmosphere_channels: int = 6,
        in_rainfall_channels: int = 1,
        forecast_horizon: int = 3,
        hidden_channels: int = 64,
        num_layers: int = 2,
        kernel_size: int = 3,
        dropout: float = 0.1,
        softplus_beta: float = 1.0,
    ) -> None:
        super().__init__()
        self.forecast_horizon = forecast_horizon
        self.softplus_beta = softplus_beta
        in_c = in_atmosphere_channels + in_rainfall_channels
        self.conv_lstm = ConvLSTM(
            input_channels=in_c,
            hidden_channels=hidden_channels,
            num_layers=num_layers,
            kernel_size=kernel_size,
            dropout=dropout,
        )
        self.head = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_channels, forecast_horizon, kernel_size=1),
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        atm = batch["atmosphere"]
        rf = batch["rainfall_history"]
        x = torch.cat([atm, rf], dim=2)
        _, last_hidden = self.conv_lstm(x)
        raw = self.head(last_hidden)
        pred = F.softplus(raw, beta=self.softplus_beta).unsqueeze(2)
        return {"prediction": pred}
