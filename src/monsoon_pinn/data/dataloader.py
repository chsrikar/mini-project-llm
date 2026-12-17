"""PyTorch DataLoader construction, collation, invalid-sample filtering, and source inspection."""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from monsoon_pinn.data.base_dataset import (
    DatasetNotConfiguredError,
    MonsoonCompositeDataset,
    SourceAvailability,
)
from monsoon_pinn.data.schema import TensorContract


def _is_sample_valid(sample: Mapping[str, Any], max_missing_fraction: float = 0.25) -> bool:
    """Check whether a sample contains valid tensors and acceptable missingness."""
    try:
        mask = sample["valid_mask"]
        tgt = sample["target"]
        atm = sample["atmosphere"]
    except KeyError:
        return False

    if not isinstance(mask, torch.Tensor) or not isinstance(tgt, torch.Tensor) or not isinstance(atm, torch.Tensor):
        return False
    if mask.numel() == 0:
        return False

    tmask = sample.get("target_mask")
    if isinstance(tmask, torch.Tensor):
        tmask_b = tmask.bool()
        if not tmask_b.any():
            return False
        if not torch.isfinite(tgt[tmask_b]).all():
            return False
        # When target_mask explicitly defines valid land cells, measure missingness on land cells
        # if valid_mask encodes land/time availability, or overall valid_mask if sea cells are 0.
        if float(mask.float().mean().item()) == 0.0:
            return False
    else:
        valid_fraction = float(mask.float().mean().item())
        if (1.0 - valid_fraction) > max_missing_fraction:
            return False
        if not torch.isfinite(tgt).all():
            return False
    return True


def monsoon_collate_fn(
    samples: Sequence[Dict[str, Any]],
    drop_invalid_samples: bool = True,
    max_missing_fraction: float = 0.25,
) -> Dict[str, Any]:
    """Collate sample dicts into a contract-compliant batch dictionary.

    Handles invalid or excessively missing samples explicitly instead of silently corrupting batches.
    """
    if not samples:
        raise ValueError("Cannot collate an empty list of samples.")

    valid_samples: List[Dict[str, Any]] = []
    dropped_count = 0
    for s in samples:
        if _is_sample_valid(s, max_missing_fraction=max_missing_fraction):
            valid_samples.append(s)
        else:
            if not drop_invalid_samples:
                raise ValueError("Encountered invalid or missing sample with drop_invalid_samples=False.")
            dropped_count += 1

    if not valid_samples:
        raise ValueError(
            f"All {len(samples)} samples in batch were invalid or exceeded max_missing_fraction={max_missing_fraction}."
        )

    batch: Dict[str, Any] = {
        "atmosphere": torch.stack([s["atmosphere"] for s in valid_samples], dim=0),
        "terrain": torch.stack([s["terrain"] for s in valid_samples], dim=0),
        "rainfall_history": torch.stack([s["rainfall_history"] for s in valid_samples], dim=0),
        "target": torch.stack([s["target"] for s in valid_samples], dim=0),
        "coordinates": torch.stack([s["coordinates"] for s in valid_samples], dim=0),
        "valid_mask": torch.stack([s["valid_mask"] for s in valid_samples], dim=0),
        "time": [s.get("time", {}) for s in valid_samples],
        "metadata": [
            {**dict(s.get("metadata", {})), "dropped_in_batch": dropped_count}
            for s in valid_samples
        ],
    }

    if all("target_mask" in s and s["target_mask"] is not None for s in valid_samples):
        batch["target_mask"] = torch.stack([s["target_mask"] for s in valid_samples], dim=0)
    if all("kerala_mask" in s and s["kerala_mask"] is not None for s in valid_samples):
        batch["kerala_mask"] = torch.stack([s["kerala_mask"] for s in valid_samples], dim=0)
    if all("physical_vars" in s and isinstance(s["physical_vars"], Mapping) for s in valid_samples):
        common_keys = set(valid_samples[0]["physical_vars"].keys())
        for s in valid_samples[1:]:
            common_keys &= set(s["physical_vars"].keys())
        if common_keys:
            batch["physical_vars"] = {
                k: torch.stack([s["physical_vars"][k] for s in valid_samples], dim=0)
                for k in sorted(common_keys)
            }

    TensorContract.validate_batch(batch)
    return batch


def build_dataloader(
    dataset: MonsoonCompositeDataset,
    batch_size: int = 8,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool = False,
    drop_invalid_samples: bool = True,
    max_missing_fraction: float = 0.25,
) -> DataLoader:
    """Build a PyTorch DataLoader for MONSOON-PINN.

    Refuses to build a loader over an unconfigured empty dataset unless samples are explicitly attached.
    """
    if len(dataset) == 0:
        report = dataset.get_availability_report()
        details = "\n".join(f"  - {name}: {status.status_message}" for name, status in report.items())
        raise DatasetNotConfiguredError(
            f"Cannot create DataLoader for split='{dataset.split}': dataset has 0 samples.\n{details}"
        )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=lambda items: monsoon_collate_fn(
            items,
            drop_invalid_samples=drop_invalid_samples,
            max_missing_fraction=max_missing_fraction,
        ),
    )


def inspect_data_sources(data_config: Mapping[str, Any]) -> Dict[str, SourceAvailability]:
    """Inspect configured dataset adapters without loading or fabricating data."""
    composite = MonsoonCompositeDataset(data_config, split="inspect")
    return composite.get_availability_report()
