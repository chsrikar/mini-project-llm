"""Resumable per-year NetCDF preprocessing CLI for MONSOON-PINN (CDS ERA5 + IMD)."""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from monsoon_pinn.data.cds_imd_loader import (
    MissingCDSCredentialsError,
    build_yearly_cache_file,
    estimate_cds_request_size,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess yearly IMD + CDS ERA5 NetCDF caches.")
    parser.add_argument("--years", type=int, nargs="*", default=None, help="Years to process (JJAS).")
    parser.add_argument("--start-date", default=None, help="Optional single range start YYYY-MM-DD.")
    parser.add_argument("--end-date", default=None, help="Optional single range end YYYY-MM-DD.")
    parser.add_argument("--out-dir", default="data/processed/yearly", help="Yearly NetCDF cache directory.")
    parser.add_argument("--raw-dir", default="data/raw", help="Raw download cache directory.")
    parser.add_argument("--srtm-path", default=None, help="Optional SRTM DEM file path.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing cached NetCDF files.")
    parser.add_argument("--estimate-only", action="store_true", help="Only print CDS request size estimate.")
    args = parser.parse_args()

    if args.start_date and args.end_date:
        s_date = date.fromisoformat(args.start_date)
        e_date = date.fromisoformat(args.end_date)
        est = estimate_cds_request_size(s_date, e_date)
        print(est.summary_text())
        if args.estimate_only:
            return 0
        try:
            out_nc = build_yearly_cache_file(
                year=s_date.year,
                out_dir=args.out_dir,
                raw_dir=args.raw_dir,
                start_date=s_date,
                end_date=e_date,
                srtm_path=args.srtm_path,
                overwrite=args.overwrite,
            )
            print(f"Wrote cached NetCDF: {out_nc}")
            return 0
        except MissingCDSCredentialsError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

    years = args.years or list(range(1981, 2026))
    for yr in years:
        est = estimate_cds_request_size(date(yr, 6, 1), date(yr, 9, 30))
        print(est.summary_text())
        if not args.estimate_only:
            try:
                out_nc = build_yearly_cache_file(
                    year=yr,
                    out_dir=args.out_dir,
                    raw_dir=args.raw_dir,
                    srtm_path=args.srtm_path,
                    overwrite=args.overwrite,
                )
                print(f"Wrote cached NetCDF: {out_nc}")
            except MissingCDSCredentialsError as exc:
                print(f"ERROR: {exc}", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
