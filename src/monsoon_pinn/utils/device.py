"""Device detection and selection utilities (CPU, CUDA, MPS)."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class DeviceInfo:
    """Summary of available compute devices."""

    selected: str
    cuda_available: bool
    cuda_device_count: int
    cuda_device_name: str | None
    mps_available: bool
    torch_version: str


def resolve_device(preference: str = "auto") -> torch.device:
    """Resolve a PyTorch compute device from preference ('auto', 'cpu', 'cuda', 'mps')."""
    pref = preference.lower().strip()
    if pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if pref == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested in configuration, but CUDA is not available.")
        return torch.device("cuda")
    if pref == "mps":
        if not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
            raise RuntimeError("MPS requested in configuration, but MPS is not available.")
        return torch.device("mps")
    if pref == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device preference '{preference}'. Use 'auto', 'cpu', 'cuda', or 'mps'.")


def get_device_info(preference: str = "auto") -> DeviceInfo:
    """Collect structured device availability information without mutating state."""
    cuda_avail = torch.cuda.is_available()
    cuda_count = torch.cuda.device_count() if cuda_avail else 0
    cuda_name = torch.cuda.get_device_name(0) if cuda_avail and cuda_count > 0 else None
    mps_avail = bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available())
    selected = str(resolve_device("cpu" if preference == "cuda" and not cuda_avail else preference))
    return DeviceInfo(
        selected=selected,
        cuda_available=cuda_avail,
        cuda_device_count=cuda_count,
        cuda_device_name=cuda_name,
        mps_available=mps_avail,
        torch_version=torch.__version__,
    )
