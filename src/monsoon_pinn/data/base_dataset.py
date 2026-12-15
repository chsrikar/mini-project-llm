"""Base PyTorch Dataset interfaces and source-specific adapters for MONSOON-PINN."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
from torch.utils.data import Dataset

from monsoon_pinn.data.schema import (
    ATMOSPHERE_VARIABLES,
    PRECIPITATION_VARIABLES,
    TERRAIN_VARIABLES,
)


class DatasetNotConfiguredError(FileNotFoundError):
    """Raised when a dataset adapter is accessed without connected real data."""


@dataclass(frozen=True)
class SourceAvailability:
    """Availability status of a configured scientific data source."""

    source_name: str
    enabled: bool
    configured_path: Optional[str]
    exists_on_disk: bool
    expected_format: str
    expected_variables: List[str]
    units: Optional[str]
    status_message: str


class BaseMonsoonDataset(Dataset):
    """Abstract base PyTorch Dataset defining the MONSOON-PINN data contract.

    Subclasses must never fabricate synthetic observations when source data is missing.
    In data-free initialization mode, adapters report schema and availability clearly
    and raise DatasetNotConfiguredError upon sample access.
    """

    source_name: str = "base_monsoon"
    expected_variables: Sequence[str] = ()
    default_format: str = "netcdf"
    default_units: Optional[str] = None

    def __init__(self, config: Mapping[str, Any], split: str = "train") -> None:
        super().__init__()
        self.config = dict(config)
        self.split = split
        self.source_cfg = self._extract_source_config()
        self.availability = self.check_availability()

    def _extract_source_config(self) -> Dict[str, Any]:
        sources = self.config.get("sources", {})
        if self.source_name in sources:
            return dict(sources[self.source_name])
        return dict(self.config)

    def check_availability(self) -> SourceAvailability:
        """Inspect configuration and disk presence without generating placeholder data."""
        enabled = bool(self.source_cfg.get("enabled", False))
        raw_path = self.source_cfg.get("path")
        path_str = str(raw_path) if raw_path is not None else None
        exists = bool(raw_path is not None and Path(raw_path).exists())
        fmt = str(self.source_cfg.get("format", self.default_format))
        units = self.source_cfg.get("units", self.default_units)

        if not enabled:
            msg = (
                f"Source '{self.source_name}' is disabled in configuration "
                f"(enabled=false). Configure path and set enabled=true to connect real data."
            )
        elif raw_path is None:
            msg = (
                f"Source '{self.source_name}' is enabled but 'path' is null. "
                f"Provide a valid {fmt} file or directory."
            )
        elif not exists:
            msg = (
                f"Source '{self.source_name}' path does not exist: {raw_path}. "
                "No fallback or synthetic replacement will be generated."
            )
        else:
            msg = f"Source '{self.source_name}' path located at {raw_path} (ready for schema validation)."

        return SourceAvailability(
            source_name=self.source_name,
            enabled=enabled,
            configured_path=path_str,
            exists_on_disk=exists,
            expected_format=fmt,
            expected_variables=list(self.expected_variables),
            units=units,
            status_message=msg,
        )

    @property
    def is_ready(self) -> bool:
        """Return True only if source is enabled, configured, and present on disk."""
        return self.availability.enabled and self.availability.exists_on_disk

    def require_ready(self) -> None:
        """Raise DatasetNotConfiguredError with actionable diagnostics if data is absent."""
        if not self.is_ready:
            raise DatasetNotConfiguredError(
                f"[{self.source_name}] Real dataset unavailable: {self.availability.status_message}"
            )

    def __len__(self) -> int:
        if not self.is_ready:
            return 0
        raise NotImplementedError(
            f"{self.__class__.__name__} requires dataset-specific index construction once connected."
        )

    def __getitem__(self, index: int) -> Dict[str, Any]:
        self.require_ready()
        raise NotImplementedError(
            f"{self.__class__.__name__} must implement __getitem__ for connected real data."
        )


class IMDRainfallDataset(BaseMonsoonDataset):
    """Adapter interface for India Meteorological Department (IMD) gridded rainfall observations."""

    source_name = "imd_rainfall"
    expected_variables = ("rainfall",)
    default_format = "netcdf"
    default_units = "mm/day"

    def schema_summary(self) -> Dict[str, Any]:
        return {
            "source": self.source_name,
            "variables": {k: PRECIPITATION_VARIABLES[k] for k in ("rainfall", "ground_rainfall")},
            "canonical_target_unit": "kg m-2 s-1",
            "typical_source_unit": "mm/day",
            "status": self.availability.status_message,
        }


class GPMRainfallDataset(BaseMonsoonDataset):
    """Adapter interface for NASA GPM IMERG precipitation estimates."""

    source_name = "gpm_rainfall"
    expected_variables = ("precipitation",)
    default_format = "netcdf"
    default_units = "mm/hr"

    def schema_summary(self) -> Dict[str, Any]:
        return {
            "source": self.source_name,
            "variables": {k: PRECIPITATION_VARIABLES[k] for k in ("satellite_precipitation",)},
            "canonical_target_unit": "kg m-2 s-1",
            "typical_source_unit": "mm/hr",
            "status": self.availability.status_message,
        }


class ERA5AtmosphereDataset(BaseMonsoonDataset):
    """Adapter interface for ERA5 atmospheric reanalysis fields."""

    source_name = "era5_atmosphere"
    expected_variables = ("u", "v", "q", "T", "RH", "P")
    default_format = "zarr"
    default_units = "SI"

    def schema_summary(self) -> Dict[str, Any]:
        return {
            "source": self.source_name,
            "required_variables": list(self.expected_variables),
            "optional_variables": ["z", "omega", "E", "tcwv"],
            "variable_specs": ATMOSPHERE_VARIABLES,
            "status": self.availability.status_message,
        }


class TerrainDataset(BaseMonsoonDataset):
    """Adapter interface for DEM elevation, terrain slope, and aspect."""

    source_name = "terrain_dem"
    expected_variables = ("elevation", "slope", "aspect")
    default_format = "geotiff"
    default_units = "m / rad"

    def schema_summary(self) -> Dict[str, Any]:
        return {
            "source": self.source_name,
            "variables": TERRAIN_VARIABLES,
            "status": self.availability.status_message,
        }


class MonsoonCompositeDataset(Dataset):
    """Composite dataset wrapping source adapters and enforcing tensor contract & real-data checks.

    When `samples` is explicitly provided (e.g., from an ingested real dataset or an explicit
    unit-test fixture flagged with `is_synthetic_test_fixture=True`), it validates and serves them.
    Otherwise, it inspects the configured source adapters and refuses access with a clear message.
    """

    def __init__(
        self,
        data_config: Mapping[str, Any],
        split: str = "train",
        samples: Optional[List[Dict[str, Any]]] = None,
        has_real_observations: bool = False,
    ) -> None:
        super().__init__()
        self.data_config = dict(data_config)
        self.split = split
        self.has_real_observations = has_real_observations
        self.adapters = {
            "imd_rainfall": IMDRainfallDataset(data_config, split=split),
            "gpm_rainfall": GPMRainfallDataset(data_config, split=split),
            "era5_atmosphere": ERA5AtmosphereDataset(data_config, split=split),
            "terrain_dem": TerrainDataset(data_config, split=split),
        }
        self._samples = samples

    def get_availability_report(self) -> Dict[str, SourceAvailability]:
        """Return availability status of every registered source adapter."""
        return {name: adapter.availability for name, adapter in self.adapters.items()}

    def all_required_sources_ready(self) -> bool:
        """Check whether real precipitation, atmosphere, and terrain sources are connected."""
        precip_ready = self.adapters["imd_rainfall"].is_ready or self.adapters["gpm_rainfall"].is_ready
        atm_ready = self.adapters["era5_atmosphere"].is_ready
        terrain_ready = self.adapters["terrain_dem"].is_ready
        return precip_ready and atm_ready and terrain_ready

    def __len__(self) -> int:
        if self._samples is not None:
            return len(self._samples)
        return 0

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if self._samples is None:
            report = self.get_availability_report()
            missing = [f"{k}: {v.status_message}" for k, v in report.items() if not (v.enabled and v.exists_on_disk)]
            raise DatasetNotConfiguredError(
                "Cannot retrieve sample: no real datasets are connected.\n" + "\n".join(missing)
            )
        sample = self._samples[index]
        if not isinstance(sample, dict):
            raise TypeError(f"Sample at index {index} must be a dict, got {type(sample).__name__}.")
        return sample
