"""Dataset schemas, tensor contract, physical units, and IMD rainfall categories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass(frozen=True)
class VariableSpec:
    """Metadata specification for a scientific variable."""

    name: str
    category: str  # precipitation | atmosphere | terrain | temporal
    canonical_unit: str
    description: str
    required: bool = True
    valid_range: Optional[Tuple[float, float]] = None


# Category A: Precipitation variables
PRECIPITATION_VARIABLES: Dict[str, VariableSpec] = {
    "rainfall": VariableSpec(
        name="rainfall",
        category="precipitation",
        canonical_unit="kg m-2 s-1",
        description="Surface precipitation rate (1 kg m-2 s-1 == 86400 mm/day for liquid water).",
        required=True,
        valid_range=(0.0, 0.05),
    ),
    "satellite_precipitation": VariableSpec(
        name="satellite_precipitation",
        category="precipitation",
        canonical_unit="kg m-2 s-1",
        description="Satellite-derived precipitation estimate (e.g., NASA GPM IMERG).",
        required=False,
        valid_range=(0.0, 0.05),
    ),
    "ground_rainfall": VariableSpec(
        name="ground_rainfall",
        category="precipitation",
        canonical_unit="kg m-2 s-1",
        description="Ground-observed gridded rainfall (e.g., IMD gridded daily rainfall).",
        required=False,
        valid_range=(0.0, 0.05),
    ),
}

# Category B: Atmospheric variables
ATMOSPHERE_VARIABLES: Dict[str, VariableSpec] = {
    "u": VariableSpec(
        name="u",
        category="atmosphere",
        canonical_unit="m s-1",
        description="Zonal (eastward) wind component.",
        required=True,
        valid_range=(-120.0, 120.0),
    ),
    "v": VariableSpec(
        name="v",
        category="atmosphere",
        canonical_unit="m s-1",
        description="Meridional (northward) wind component.",
        required=True,
        valid_range=(-120.0, 120.0),
    ),
    "q": VariableSpec(
        name="q",
        category="atmosphere",
        canonical_unit="kg kg-1",
        description="Specific humidity.",
        required=True,
        valid_range=(0.0, 0.06),
    ),
    "T": VariableSpec(
        name="T",
        category="atmosphere",
        canonical_unit="K",
        description="Air temperature.",
        required=True,
        valid_range=(170.0, 340.0),
    ),
    "RH": VariableSpec(
        name="RH",
        category="atmosphere",
        canonical_unit="1",
        description="Relative humidity as dimensionless fraction [0, 1].",
        required=True,
        valid_range=(0.0, 1.05),
    ),
    "P": VariableSpec(
        name="P",
        category="atmosphere",
        canonical_unit="Pa",
        description="Surface or level atmospheric pressure.",
        required=True,
        valid_range=(1000.0, 110000.0),
    ),
    "z": VariableSpec(
        name="z",
        category="atmosphere",
        canonical_unit="m2 s-2",
        description="Geopotential (optional).",
        required=False,
    ),
    "omega": VariableSpec(
        name="omega",
        category="atmosphere",
        canonical_unit="Pa s-1",
        description="Vertical pressure velocity (optional).",
        required=False,
    ),
    "E": VariableSpec(
        name="E",
        category="atmosphere",
        canonical_unit="kg m-2 s-1",
        description="Surface evaporation flux (positive upward, optional).",
        required=False,
    ),
    "tcwv": VariableSpec(
        name="tcwv",
        category="atmosphere",
        canonical_unit="kg m-2",
        description="Total column water vapor / precipitable water (optional).",
        required=False,
        valid_range=(0.0, 120.0),
    ),
    "viwve": VariableSpec(
        name="viwve",
        category="atmosphere",
        canonical_unit="kg m-1 s-1",
        description="Vertical integral of eastward water vapour flux.",
        required=False,
    ),
    "viwvn": VariableSpec(
        name="viwvn",
        category="atmosphere",
        canonical_unit="kg m-1 s-1",
        description="Vertical integral of northward water vapour flux.",
        required=False,
    ),
    "div_f": VariableSpec(
        name="div_f",
        category="atmosphere",
        canonical_unit="kg m-2 s-1",
        description="Vertical integral of divergence of moisture flux.",
        required=False,
    ),
    "dw_dt": VariableSpec(
        name="dw_dt",
        category="atmosphere",
        canonical_unit="kg m-2 s-1",
        description="Time tendency of total column water vapour dW/dt.",
        required=False,
    ),
}

# Category C: Terrain variables
TERRAIN_VARIABLES: Dict[str, VariableSpec] = {
    "elevation": VariableSpec(
        name="elevation",
        category="terrain",
        canonical_unit="m",
        description="Terrain surface elevation above mean sea level.",
        required=True,
        valid_range=(-500.0, 9000.0),
    ),
    "slope": VariableSpec(
        name="slope",
        category="terrain",
        canonical_unit="rad",
        description="Terrain slope magnitude.",
        required=True,
        valid_range=(0.0, np.pi / 2.0),
    ),
    "aspect": VariableSpec(
        name="aspect",
        category="terrain",
        canonical_unit="rad",
        description="Terrain aspect angle.",
        required=True,
        valid_range=(-np.pi, 2.0 * np.pi),
    ),
}

# Category D: Temporal variables
TEMPORAL_VARIABLES: Dict[str, VariableSpec] = {
    "timestamp": VariableSpec(
        name="timestamp",
        category="temporal",
        canonical_unit="ISO-8601",
        description="UTC observation timestamp.",
        required=True,
    ),
    "day_of_year": VariableSpec(
        name="day_of_year",
        category="temporal",
        canonical_unit="day",
        description="Day of year [1, 366].",
        required=True,
    ),
    "month": VariableSpec(
        name="month",
        category="temporal",
        canonical_unit="month",
        description="Calendar month [1, 12].",
        required=True,
    ),
    "monsoon_phase": VariableSpec(
        name="monsoon_phase",
        category="temporal",
        canonical_unit="categorical",
        description="Monsoon phase (pre-monsoon, onset, active, break, withdrawal).",
        required=False,
    ),
}

ALL_VARIABLE_SPECS: Dict[str, VariableSpec] = {
    **PRECIPITATION_VARIABLES,
    **ATMOSPHERE_VARIABLES,
    **TERRAIN_VARIABLES,
    **TEMPORAL_VARIABLES,
}

# Official India Meteorological Department (IMD) 24-hour rainfall categories (mm/day)
# Reference: IMD Forecasting Circular / Terminology for Rainfall Intensity
IMD_RAINFALL_CATEGORIES_MM_DAY: Dict[str, Tuple[float, float]] = {
    "no_rain": (0.0, 0.0),
    "very_light": (0.1, 2.4),
    "light": (2.5, 15.5),
    "moderate": (15.6, 64.4),
    "heavy": (64.5, 115.5),
    "very_heavy": (115.6, 204.4),
    "extremely_heavy": (204.5, float("inf")),
}


class UnitConversionError(ValueError):
    """Raised when unit conversion between physical units is invalid or unsupported."""


_UNIT_CONVERTERS: Dict[Tuple[str, str], Callable[[Any], Any]] = {
    # Precipitation rate: 1 mm/day = 1 kg m-2 / 86400 s
    ("mm/day", "kg m-2 s-1"): lambda x: x / 86400.0,
    ("kg m-2 s-1", "mm/day"): lambda x: x * 86400.0,
    ("mm/hr", "kg m-2 s-1"): lambda x: x / 3600.0,
    ("kg m-2 s-1", "mm/hr"): lambda x: x * 3600.0,
    ("mm/hr", "mm/day"): lambda x: x * 24.0,
    ("mm/day", "mm/hr"): lambda x: x / 24.0,
    # Pressure
    ("hPa", "Pa"): lambda x: x * 100.0,
    ("Pa", "hPa"): lambda x: x / 100.0,
    ("mb", "Pa"): lambda x: x * 100.0,
    # Temperature
    ("degC", "K"): lambda x: x + 273.15,
    ("C", "K"): lambda x: x + 273.15,
    ("K", "degC"): lambda x: x - 273.15,
    # Specific humidity
    ("g/kg", "kg kg-1"): lambda x: x * 1e-3,
    ("g kg-1", "kg kg-1"): lambda x: x * 1e-3,
    ("kg kg-1", "g/kg"): lambda x: x * 1e3,
    # Relative humidity
    ("%", "1"): lambda x: x / 100.0,
    ("percent", "1"): lambda x: x / 100.0,
    ("1", "%"): lambda x: x * 100.0,
    # Angles
    ("deg", "rad"): lambda x: np.deg2rad(x),
    ("rad", "deg"): lambda x: np.rad2deg(x),
}


def convert_units(values: Any, from_unit: str, to_unit: str) -> Any:
    """Convert numerical values between documented physical units."""
    src = from_unit.strip()
    dst = to_unit.strip()
    if src == dst:
        return values
    key = (src, dst)
    if key not in _UNIT_CONVERTERS:
        raise UnitConversionError(
            f"Unsupported unit conversion from '{from_unit}' to '{to_unit}'. "
            "Register an explicit conversion before ingesting data."
        )
    return _UNIT_CONVERTERS[key](values)


@dataclass(frozen=True)
class TensorContract:
    """Expected tensor contract for a MONSOON-PINN batch or sample."""

    required_keys: Tuple[str, ...] = (
        "atmosphere",
        "terrain",
        "rainfall_history",
        "target",
        "coordinates",
        "time",
        "valid_mask",
        "metadata",
    )
    optional_keys: Tuple[str, ...] = (
        "target_mask",
        "kerala_mask",
        "physical_vars",
    )

    @staticmethod
    def validate_batch(
        batch: Mapping[str, Any],
        t_in: Optional[int] = None,
        t_out: Optional[int] = None,
        c_atm: Optional[int] = None,
        c_terrain: Optional[int] = None,
    ) -> None:
        """Validate batch dictionary keys, tensor ranks, and aligned spatial/temporal dimensions."""
        required = TensorContract().required_keys
        missing = [k for k in required if k not in batch]
        if missing:
            raise ValueError(f"Batch violates tensor contract; missing keys: {missing}")

        atm = batch["atmosphere"]
        ter = batch["terrain"]
        rf = batch["rainfall_history"]
        tgt = batch["target"]
        coords = batch["coordinates"]
        mask = batch["valid_mask"]

        for name, tensor, expected_ndim in (
            ("atmosphere", atm, 5),
            ("terrain", ter, 4),
            ("rainfall_history", rf, 5),
            ("target", tgt, 5),
            ("coordinates", coords, 4),
            ("valid_mask", mask, 5),
        ):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"Batch entry '{name}' must be torch.Tensor, got {type(tensor).__name__}.")
            if tensor.ndim != expected_ndim:
                raise ValueError(
                    f"Batch entry '{name}' expected {expected_ndim}D tensor, got shape {tuple(tensor.shape)}."
                )

        b, t, ca, h, w = atm.shape
        if ter.shape[0] != b or ter.shape[2:] != (h, w):
            raise ValueError(f"Terrain shape {tuple(ter.shape)} incompatible with atmosphere {(b, t, ca, h, w)}.")
        if rf.shape != (b, t, 1, h, w):
            raise ValueError(f"rainfall_history shape {tuple(rf.shape)} expected {(b, t, 1, h, w)}.")
        if tgt.shape[0] != b or tgt.shape[2:] != (1, h, w):
            raise ValueError(f"target shape {tuple(tgt.shape)} incompatible with {(b, 'T_out', 1, h, w)}.")
        if coords.shape != (b, 2, h, w):
            raise ValueError(f"coordinates shape {tuple(coords.shape)} expected {(b, 2, h, w)}.")
        if mask.shape != (b, t, 1, h, w):
            raise ValueError(f"valid_mask shape {tuple(mask.shape)} expected {(b, t, 1, h, w)}.")

        if "target_mask" in batch and batch["target_mask"] is not None:
            tmask = batch["target_mask"]
            if not isinstance(tmask, torch.Tensor) or tmask.shape != tgt.shape:
                raise ValueError(
                    f"Optional 'target_mask' must match target shape {tuple(tgt.shape)}, "
                    f"got {type(tmask).__name__} {getattr(tmask, 'shape', None)}."
                )

        if "kerala_mask" in batch and batch["kerala_mask"] is not None:
            kmask = batch["kerala_mask"]
            if not isinstance(kmask, torch.Tensor) or kmask.shape not in (tgt.shape, (b, 1, h, w)):
                raise ValueError(
                    f"Optional 'kerala_mask' must have shape {tuple(tgt.shape)} or {(b, 1, h, w)}, "
                    f"got {type(kmask).__name__} {getattr(kmask, 'shape', None)}."
                )

        if "physical_vars" in batch and batch["physical_vars"] is not None:
            pvars = batch["physical_vars"]
            if not isinstance(pvars, Mapping):
                raise TypeError(f"Optional 'physical_vars' must be a mapping, got {type(pvars).__name__}.")
            for pv_name, pv_val in pvars.items():
                if not isinstance(pv_val, torch.Tensor):
                    raise TypeError(
                        f"physical_vars['{pv_name}'] must be torch.Tensor, got {type(pv_val).__name__}."
                    )
                if pv_val.shape[0] != b or pv_val.shape[-2:] != (h, w):
                    raise ValueError(
                        f"physical_vars['{pv_name}'] shape {tuple(pv_val.shape)} incompatible with batch={b}, spatial={(h, w)}."
                    )

        if t_in is not None and t != t_in:
            raise ValueError(f"Expected input time steps T={t_in}, got {t}.")
        if t_out is not None and tgt.shape[1] != t_out:
            raise ValueError(f"Expected forecast horizon T_out={t_out}, got {tgt.shape[1]}.")
        if c_atm is not None and ca != c_atm:
            raise ValueError(f"Expected C_atm={c_atm}, got {ca}.")
        if c_terrain is not None and ter.shape[1] != c_terrain:
            raise ValueError(f"Expected C_terrain={c_terrain}, got {ter.shape[1]}.")


def describe_expected_schema() -> Dict[str, Any]:
    """Return a human-readable summary of all expected dataset schemas and tensor shapes."""
    return {
        "tensor_contract": {
            "atmosphere": "[B, T, C_atm, H, W]",
            "terrain": "[B, C_terrain, H, W]",
            "rainfall_history": "[B, T, 1, H, W]",
            "target": "[B, T_out, 1, H, W]",
            "coordinates": "[B, 2, H, W]",
            "valid_mask": "[B, T, 1, H, W]",
            "time": "Temporal metadata dictionary/tensor",
            "metadata": "Sample provenance, physical units, and availability flags",
        },
        "variables": {
            "precipitation": list(PRECIPITATION_VARIABLES.keys()),
            "atmosphere": list(ATMOSPHERE_VARIABLES.keys()),
            "terrain": list(TERRAIN_VARIABLES.keys()),
            "temporal": list(TEMPORAL_VARIABLES.keys()),
        },
        "imd_categories_mm_day": IMD_RAINFALL_CATEGORIES_MM_DAY,
    }
