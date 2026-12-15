"""Data engineering, validation, schema, and DataLoader interfaces for MONSOON-PINN."""

from monsoon_pinn.data.base_dataset import (
    BaseMonsoonDataset,
    DatasetNotConfiguredError,
    ERA5AtmosphereDataset,
    GPMRainfallDataset,
    IMDRainfallDataset,
    MonsoonCompositeDataset,
    SourceAvailability,
    TerrainDataset,
)
from monsoon_pinn.data.dataloader import build_dataloader, inspect_data_sources, monsoon_collate_fn
from monsoon_pinn.data.missing_values import MissingDataError, MissingValueReport, handle_missing_values, identify_missing
from monsoon_pinn.data.normalization import ChannelNormalizer, NormalizationError
from monsoon_pinn.data.preprocessing import (
    build_provenance_manifest,
    compute_terrain_slope_aspect,
    open_chunked_dataset,
    standardize_variable_units,
)
from monsoon_pinn.data.schema import (
    ALL_VARIABLE_SPECS,
    ATMOSPHERE_VARIABLES,
    IMD_RAINFALL_CATEGORIES_MM_DAY,
    PRECIPITATION_VARIABLES,
    TEMPORAL_VARIABLES,
    TERRAIN_VARIABLES,
    TensorContract,
    UnitConversionError,
    VariableSpec,
    convert_units,
    describe_expected_schema,
)
from monsoon_pinn.data.spatial_alignment import SpatialGridSpec, compute_spherical_grid_spacing_meters
from monsoon_pinn.data.temporal_alignment import TemporalWindow, build_chronological_windows, encode_temporal_features
from monsoon_pinn.data.validation import (
    DataValidationError,
    ValidationReport,
    validate_coordinates,
    validate_manifest_integrity,
    validate_required_variables,
    validate_sample_dict,
    validate_temporal_splits_no_leakage,
    validate_units_metadata,
)

__all__ = [
    "BaseMonsoonDataset",
    "IMDRainfallDataset",
    "GPMRainfallDataset",
    "ERA5AtmosphereDataset",
    "TerrainDataset",
    "MonsoonCompositeDataset",
    "DatasetNotConfiguredError",
    "SourceAvailability",
    "build_dataloader",
    "inspect_data_sources",
    "monsoon_collate_fn",
    "MissingDataError",
    "MissingValueReport",
    "handle_missing_values",
    "identify_missing",
    "ChannelNormalizer",
    "NormalizationError",
    "open_chunked_dataset",
    "standardize_variable_units",
    "compute_terrain_slope_aspect",
    "build_provenance_manifest",
    "ALL_VARIABLE_SPECS",
    "ATMOSPHERE_VARIABLES",
    "PRECIPITATION_VARIABLES",
    "TERRAIN_VARIABLES",
    "TEMPORAL_VARIABLES",
    "IMD_RAINFALL_CATEGORIES_MM_DAY",
    "TensorContract",
    "UnitConversionError",
    "VariableSpec",
    "convert_units",
    "describe_expected_schema",
    "SpatialGridSpec",
    "compute_spherical_grid_spacing_meters",
    "TemporalWindow",
    "build_chronological_windows",
    "encode_temporal_features",
    "DataValidationError",
    "ValidationReport",
    "validate_required_variables",
    "validate_coordinates",
    "validate_units_metadata",
    "validate_temporal_splits_no_leakage",
    "validate_manifest_integrity",
    "validate_sample_dict",
]
