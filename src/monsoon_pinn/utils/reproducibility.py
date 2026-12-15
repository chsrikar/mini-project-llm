"""Reproducibility utilities: random seeds, deterministic mode, and dependency snapshots."""

from __future__ import annotations

import importlib.metadata
import os
import platform
import random
import sys
from typing import Any, Dict, Iterable

import numpy as np
import torch


def set_seed(seed: int, deterministic: bool = True) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass


def capture_environment(
    packages: Iterable[str] = (
        "torch",
        "numpy",
        "scipy",
        "PyYAML",
        "matplotlib",
        "pytest",
        "xarray",
        "rioxarray",
        "netCDF4",
        "zarr",
        "rasterio",
        "geopandas",
        "cartopy",
        "mlflow",
    ),
) -> Dict[str, Any]:
    """Capture Python, OS, and installed package versions for experiment provenance."""
    pkg_versions: Dict[str, str] = {}
    for pkg in packages:
        try:
            pkg_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            pkg_versions[pkg] = "not_installed"

    return {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": pkg_versions,
    }
