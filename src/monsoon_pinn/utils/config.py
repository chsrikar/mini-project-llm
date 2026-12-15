"""YAML configuration loading and validation utilities."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml


class ConfigError(ValueError):
    """Raised when configuration files are missing or structurally invalid."""


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Load a YAML file into a dictionary with clear error reporting."""
    file_path = Path(path)
    if not file_path.exists():
        raise ConfigError(f"Configuration file not found: {file_path}")
    with file_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"Configuration root in {file_path} must be a mapping.")
    return data


def deep_merge(base: Mapping[str, Any], overrides: Mapping[str, Any]) -> Dict[str, Any]:
    """Recursively merge two mappings without mutating inputs."""
    result: Dict[str, Any] = dict(base)
    for key, value in overrides.items():
        if key in result and isinstance(result[key], Mapping) and isinstance(value, Mapping):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    return result


@dataclass(frozen=True)
class ProjectConfig:
    """Immutable bundle of MONSOON-PINN YAML configurations."""

    data: Dict[str, Any] = field(default_factory=dict)
    model: Dict[str, Any] = field(default_factory=dict)
    physics: Dict[str, Any] = field(default_factory=dict)
    training: Dict[str, Any] = field(default_factory=dict)
    experiment: Dict[str, Any] = field(default_factory=dict)
    config_dir: Path = Path("configs")

    def validate(self) -> None:
        """Perform structural validation across all configuration sections."""
        required_data_keys = {"region", "temporal", "sources", "variables", "preprocessing", "dataloader"}
        missing_data = required_data_keys - set(self.data.keys())
        if missing_data:
            raise ConfigError(f"data.yaml missing required sections: {sorted(missing_data)}")

        bbox = self.data["region"].get("bounding_box", {})
        if bbox.get("lat_min", 0) >= bbox.get("lat_max", 0):
            raise ConfigError("region.bounding_box.lat_min must be < lat_max.")
        if bbox.get("lon_min", 0) >= bbox.get("lon_max", 0):
            raise ConfigError("region.bounding_box.lon_min must be < lon_max.")

        temporal = self.data["temporal"]
        if temporal.get("input_steps", 0) < 1:
            raise ConfigError("temporal.input_steps must be >= 1.")
        if temporal.get("forecast_horizon", 0) < 1:
            raise ConfigError("temporal.forecast_horizon must be >= 1.")

        splits = temporal.get("splits", {})
        train_years = splits.get("train_years")
        val_years = splits.get("val_years")
        test_years = splits.get("test_years")
        if train_years and val_years and train_years[1] >= val_years[0]:
            raise ConfigError("Chronological split violation: train_years must precede val_years.")
        if val_years and test_years and val_years[1] >= test_years[0]:
            raise ConfigError("Chronological split violation: val_years must precede test_years.")

        if "architecture" not in self.model:
            raise ConfigError("model.yaml missing 'architecture' section.")
        if "modules" not in self.physics or "constants" not in self.physics:
            raise ConfigError("physics.yaml missing 'modules' or 'constants' section.")
        if "training" not in self.training or "loss" not in self.training:
            raise ConfigError("training.yaml missing 'training' or 'loss' section.")


def load_config_bundle(
    config_dir: str | Path = "configs",
    overrides: Optional[Mapping[str, Mapping[str, Any]]] = None,
) -> ProjectConfig:
    """Load data, model, physics, training, and experiment configs from a directory."""
    root = Path(config_dir)
    bundle = {
        "data": load_yaml(root / "data.yaml"),
        "model": load_yaml(root / "model.yaml"),
        "physics": load_yaml(root / "physics.yaml"),
        "training": load_yaml(root / "training.yaml"),
        "experiment": load_yaml(root / "experiment.yaml"),
    }
    if overrides:
        for section, section_overrides in overrides.items():
            if section in bundle:
                bundle[section] = deep_merge(bundle[section], section_overrides)
    cfg = ProjectConfig(
        data=bundle["data"],
        model=bundle["model"],
        physics=bundle["physics"],
        training=bundle["training"],
        experiment=bundle["experiment"],
        config_dir=root,
    )
    cfg.validate()
    return cfg
