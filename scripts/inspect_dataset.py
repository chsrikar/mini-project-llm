"""Inspect configured dataset adapters, expected schemas, and manifest status."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from monsoon_pinn.data.dataloader import inspect_data_sources
from monsoon_pinn.data.schema import describe_expected_schema
from monsoon_pinn.utils.config import load_config_bundle


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect MONSOON-PINN dataset sources and schemas.")
    parser.add_argument("--config-dir", default="configs", help="Config directory path.")
    args = parser.parse_args()

    cfg = load_config_bundle(args.config_dir)
    print("Expected Schema:")
    print(json.dumps(describe_expected_schema(), indent=2))
    print("\nConfigured Source Availability:")
    for name, status in inspect_data_sources(cfg.data).items():
        print(f"- {name}: {status.status_message}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
