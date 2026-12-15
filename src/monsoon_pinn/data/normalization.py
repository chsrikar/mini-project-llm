"""Training-only channel normalization utilities for heterogeneous atmospheric/terrain variables."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch


class NormalizationError(RuntimeError):
    """Raised when normalization is misused (e.g., fitting on validation/test data)."""


class ChannelNormalizer:
    """Mask-aware per-channel normalizer fitted strictly on training partition data.

    Atmospheric channels (wind, humidity, temperature, pressure) have vastly different
    scales and statistical distributions; normalization is always performed per-channel.
    """

    def __init__(self, method: str = "standard", eps: float = 1e-6) -> None:
        if method not in ("standard", "minmax"):
            raise ValueError(f"Unsupported normalization method '{method}'. Use 'standard' or 'minmax'.")
        self.method = method
        self.eps = eps
        self.fitted: bool = False
        self.fitted_on_split: Optional[str] = None
        self.shift: Optional[np.ndarray] = None
        self.scale: Optional[np.ndarray] = None

    def fit(
        self,
        data: np.ndarray,
        channel_axis: int = 1,
        valid_mask: Optional[np.ndarray] = None,
        split_name: str = "train",
    ) -> "ChannelNormalizer":
        """Fit per-channel statistics strictly on training data."""
        if split_name != "train":
            raise NormalizationError(
                f"Data leakage violation: ChannelNormalizer.fit() called on split='{split_name}'. "
                "Normalization statistics must be fitted exclusively on the training partition."
            )

        arr = np.asarray(data, dtype=np.float64)
        moved = np.moveaxis(arr, channel_axis, 0)
        num_channels = moved.shape[0]
        flat = moved.reshape(num_channels, -1)

        if valid_mask is not None:
            mask_arr = np.asarray(valid_mask, dtype=bool)
            if mask_arr.shape != arr.shape:
                mask_arr = np.broadcast_to(mask_arr, arr.shape)
            mask_flat = np.moveaxis(mask_arr, channel_axis, 0).reshape(num_channels, -1)
        else:
            mask_flat = np.isfinite(flat)

        shift = np.zeros(num_channels, dtype=np.float64)
        scale = np.ones(num_channels, dtype=np.float64)

        for c in range(num_channels):
            vals = flat[c][mask_flat[c] & np.isfinite(flat[c])]
            if vals.size == 0:
                raise NormalizationError(f"Channel {c} has zero valid finite observations during fit().")
            if self.method == "standard":
                shift[c] = float(np.mean(vals))
                scale[c] = max(float(np.std(vals)), self.eps)
            else:
                vmin = float(np.min(vals))
                vmax = float(np.max(vals))
                shift[c] = vmin
                scale[c] = max(vmax - vmin, self.eps)

        self.shift = shift.astype(np.float32)
        self.scale = scale.astype(np.float32)
        self.fitted = True
        self.fitted_on_split = split_name
        return self

    def transform(self, data: np.ndarray | torch.Tensor, channel_axis: int = 1) -> np.ndarray | torch.Tensor:
        """Apply fitted per-channel normalization."""
        if not self.fitted or self.shift is None or self.scale is None:
            raise NormalizationError("ChannelNormalizer must be fitted on training data before calling transform().")

        if isinstance(data, torch.Tensor):
            shape = [1] * data.ndim
            shape[channel_axis] = -1
            shift_t = torch.as_tensor(self.shift, dtype=data.dtype, device=data.device).view(*shape)
            scale_t = torch.as_tensor(self.scale, dtype=data.dtype, device=data.device).view(*shape)
            return (data - shift_t) / scale_t

        arr = np.asarray(data, dtype=np.float32)
        shape = [1] * arr.ndim
        shape[channel_axis] = -1
        return (arr - self.shift.reshape(shape)) / self.scale.reshape(shape)

    def inverse_transform(self, data: np.ndarray | torch.Tensor, channel_axis: int = 1) -> np.ndarray | torch.Tensor:
        """Invert per-channel normalization back to physical units."""
        if not self.fitted or self.shift is None or self.scale is None:
            raise NormalizationError("ChannelNormalizer must be fitted before calling inverse_transform().")

        if isinstance(data, torch.Tensor):
            shape = [1] * data.ndim
            shape[channel_axis] = -1
            shift_t = torch.as_tensor(self.shift, dtype=data.dtype, device=data.device).view(*shape)
            scale_t = torch.as_tensor(self.scale, dtype=data.dtype, device=data.device).view(*shape)
            return data * scale_t + shift_t

        arr = np.asarray(data, dtype=np.float32)
        shape = [1] * arr.ndim
        shape[channel_axis] = -1
        return arr * self.scale.reshape(shape) + self.shift.reshape(shape)

    def to_dict(self) -> Dict[str, object]:
        return {
            "method": self.method,
            "eps": self.eps,
            "fitted": self.fitted,
            "fitted_on_split": self.fitted_on_split,
            "shift": self.shift.tolist() if self.shift is not None else None,
            "scale": self.scale.tolist() if self.scale is not None else None,
        }

    def save(self, path: str | Path) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ChannelNormalizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        obj = cls(method=payload["method"], eps=float(payload["eps"]))
        obj.fitted = bool(payload["fitted"])
        obj.fitted_on_split = payload.get("fitted_on_split")
        if payload["shift"] is not None:
            obj.shift = np.array(payload["shift"], dtype=np.float32)
        if payload["scale"] is not None:
            obj.scale = np.array(payload["scale"], dtype=np.float32)
        return obj
