"""Validate data configuration, dataset manifests, and source availability."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from monsoon_pinn.data.dataloader import inspect_data_sources
from monsoon_pinn.data.validation import validate_manifest_integrity
from monsoon_pinn.utils.config import load_config_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate MONSOON-PINN data config and manifests.")
    parser.add_argument("--config-dir", default="configs", help="Config directory path.")
    parser.add_argument("--manifest", default=None, help="Optional path to dataset manifest JSON.")
    args = parser.parse_args()

    cfg = load_config_bundle(args.config_dir)
    print("Data configuration schema & chronological split rules: VALID")

    availability = inspect_data_sources(cfg.data)
    missing = [name for name, st in availability.items() if not (st.enabled and st.exists_on_disk)]
    for name, st in availability.items():
        print(f"  [{name}] {st.status_message}")

    if args.manifest is not None:
        manifest_path = Path(args.manifest)
        if not manifest_path.exists():
            print(f"ERROR: Manifest file not found: {manifest_path}")
            return 1
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        rep = validate_manifest_integrity(manifest)
        if not rep.passed:
            print("Manifest validation FAILED:", rep.errors)
            return 1
        print("Manifest validation: PASSED")

    if missing:
        print(f"\nNote: {len(missing)} dataset sources are not connected yet: {missing}.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
