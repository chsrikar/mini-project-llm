"""Dataset adapter for cached yearly real IMD + ARCO-ERA5 NetCDF files."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch

from monsoon_pinn.data.base_dataset import BaseMonsoonDataset, DatasetNotConfiguredError
from monsoon_pinn.data.normalization import ChannelNormalizer
from monsoon_pinn.data.temporal_alignment import encode_temporal_features


ATMOSPHERE_CHANNELS_21: Tuple[str, ...] = (
    "u_850",
    "u_700",
    "u_500",
    "v_850",
    "v_700",
    "v_500",
    "q_850",
    "q_700",
    "q_500",
    "T_850",
    "T_700",
    "T_500",
    "RH_850",
    "RH_700",
    "RH_500",
    "sp",
    "tcwv",
    "viwve",
    "viwvn",
    "E_past",
    "div_f_past",
)


class RealMonsoonYearDataset(BaseMonsoonDataset):
    """PyTorch Dataset over yearly cached NetCDF files produced by preprocess_yearly_cache.py.

    Guarantees:
    - Windows (T input days ending at D -> target day D+1) NEVER cross from one monsoon season/year into another.
    - Day D+1 evaporation (E), moisture flux divergence (div_f), and dW/dt go ONLY into `physical_vars`,
      never into `atmosphere` model inputs.
    - Sea and missing IMD cells are masked via `target_mask` (all valid IMD land cells) and `kerala_mask`
      (Kerala-only evaluation mask).
    - `ChannelNormalizer` is fitted strictly on `split='train'` and reused for `val` and `test`.
    """

    source_name = "era5_atmosphere"
    expected_variables = ATMOSPHERE_CHANNELS_21
    default_format = "netcdf"
    default_units = "SI"

    def __init__(
        self,
        data_config: Mapping[str, Any],
        cache_dir: str | Path,
        split: str = "train",
        normalizer: Optional[ChannelNormalizer] = None,
        terrain_normalizer: Optional[ChannelNormalizer] = None,
        years_override: Optional[Sequence[int]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        super().__init__(data_config, split=split)
        self.has_real_observations = False

        temporal = data_config.get("temporal", {})
        self.input_steps = int(temporal.get("input_steps", 7))
        self.forecast_horizon = int(temporal.get("forecast_horizon", 1))
        if self.forecast_horizon != 1:
            raise ValueError(
                f"RealMonsoonYearDataset currently aligns target to D+1 (forecast_horizon=1), got {self.forecast_horizon}."
            )
        self.stride = int(temporal.get("stride", 1))

        if years_override is not None:
            self.years = sorted(int(y) for y in years_override)
        else:
            splits = temporal.get("splits", {})
            yr_range = splits.get(f"{split}_years")
            if not yr_range or len(yr_range) != 2:
                raise ValueError(f"Missing split year range '{split}_years' in temporal.splits config.")
            self.years = list(range(int(yr_range[0]), int(yr_range[1]) + 1))

        self._year_records: List[Dict[str, Any]] = []
        self._index: List[Tuple[int, int]] = []  # (year_record_idx, start_day_idx)
        self._load_available_years()

        self.normalizer = normalizer
        self.terrain_normalizer = terrain_normalizer
        if self._year_records:
            self.has_real_observations = True
            if split == "train" and self.normalizer is None:
                self.normalizer = self._fit_atmosphere_normalizer()
            if split == "train" and self.terrain_normalizer is None:
                self.terrain_normalizer = self._fit_terrain_normalizer()

    def _load_available_years(self) -> None:
        if not self.cache_dir.exists():
            return
        try:
            import xarray as xr
        except ImportError as exc:
            raise ImportError("xarray and netCDF4 are required to read cached yearly NetCDF files.") from exc

        for yr in self.years:
            nc_path = self.cache_dir / f"monsoon_{yr}.nc"
            if not nc_path.exists():
                continue
            with xr.open_dataset(nc_path) as ds:
                # Atmosphere [N_days, 21, H, W]
                atm_arrays = [ds[var].values.astype(np.float32) for var in ATMOSPHERE_CHANNELS_21]
                atm = np.stack(atm_arrays, axis=1)  # [N_days, 21, H, W]

                rain_raw = ds["rainfall"].values.astype(np.float32)  # [N_days, H, W] in kg m-2 s-1
                rain_valid = np.isfinite(rain_raw) & (rain_raw >= 0.0)
                rain = np.where(rain_valid, rain_raw, 0.0).astype(np.float32)

                e_d1 = ds["evaporation"].values.astype(np.float32)  # [N_days, H, W]
                if not np.isfinite(e_d1).all():
                    raise ValueError(
                        f"Cached file {nc_path} contains non-finite values in 'evaporation'; "
                        "refusing to interpolate or zero-fill evaporation."
                    )
                div_d1 = ds["div_f"].values.astype(np.float32)      # [N_days, H, W]
                dw_dt_d1 = ds["dw_dt"].values.astype(np.float32)    # [N_days, H, W]

                elev = ds["elevation"].values.astype(np.float32)
                slope = ds["slope"].values.astype(np.float32)
                aspect = ds["aspect"].values.astype(np.float32)
                terrain = np.stack([elev, slope, aspect], axis=0)  # [3, H, W]

                lats = ds["lat"].values.astype(np.float32)
                lons = ds["lon"].values.astype(np.float32)
                lat_2d, lon_2d = np.meshgrid(lats, lons, indexing="ij")
                coords = np.stack([lat_2d, lon_2d], axis=0).astype(np.float32)

                kerala_mask = ds["kerala_mask"].values.astype(np.float32)  # [H, W]
                land_mask = ds["land_mask"].values.astype(np.float32)      # [H, W]
                times = [
                    datetime.fromisoformat(str(t)[:19]).replace(tzinfo=timezone.utc)
                    for t in ds["time"].values
                ]

                terrain_source = str(ds.attrs.get("terrain_source", "unknown"))

            n_days = atm.shape[0]
            total_len = self.input_steps + self.forecast_horizon
            if n_days < total_len:
                continue

            rec_idx = len(self._year_records)
            self._year_records.append(
                {
                    "year": yr,
                    "path": str(nc_path),
                    "atm": atm,
                    "rain": rain,
                    "rain_valid": rain_valid.astype(np.float32),
                    "E": e_d1,
                    "div_f": div_d1,
                    "dw_dt": dw_dt_d1,
                    "terrain": terrain,
                    "coords": coords,
                    "kerala_mask": kerala_mask,
                    "land_mask": land_mask,
                    "times": times,
                    "terrain_source": terrain_source,
                }
            )
            # Construct windows strictly inside this single year's JJAS season (never cross seasons!)
            for start in range(0, n_days - total_len + 1, self.stride):
                t_slice = times[start : start + total_len]
                contiguous = all(
                    0 < (t_slice[k + 1] - t_slice[k]).total_seconds() <= 86400.0 * 1.25
                    for k in range(len(t_slice) - 1)
                )
                if contiguous:
                    self._index.append((rec_idx, start))

    def _fit_atmosphere_normalizer(self) -> ChannelNormalizer:
        norm = ChannelNormalizer(
            method=str(self.config.get("preprocessing", {}).get("normalization", {}).get("method", "standard")),
            eps=float(self.config.get("preprocessing", {}).get("normalization", {}).get("eps", 1e-6)),
        )
        stacked = np.concatenate([rec["atm"] for rec in self._year_records], axis=0)  # [TotalDays, 21, H, W]
        return norm.fit(stacked, channel_axis=1, split_name="train")

    def _fit_terrain_normalizer(self) -> ChannelNormalizer:
        norm = ChannelNormalizer(method="standard", eps=1e-6)
        # Terrain is static [3, H, W] -> [1, 3, H, W]
        stacked = np.stack([rec["terrain"] for rec in self._year_records], axis=0)
        return norm.fit(stacked, channel_axis=1, split_name="train")

    @property
    def is_ready(self) -> bool:
        return len(self._index) > 0

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if not self._index:
            raise DatasetNotConfiguredError(
                f"No cached yearly NetCDF files found in {self.cache_dir} for split='{self.split}' "
                f"(years={self.years}). Run the yearly preprocessing script first."
            )

        rec_idx, start = self._index[index]
        rec = self._year_records[rec_idx]
        end_in = start + self.input_steps
        target_idx = end_in  # Day D+1

        atm_win = rec["atm"][start:end_in]  # [T, 21, H, W]
        if self.normalizer is not None:
            atm_win = self.normalizer.transform(atm_win, channel_axis=1)

        terrain_arr = rec["terrain"]
        if self.terrain_normalizer is not None:
            terrain_arr = self.terrain_normalizer.transform(terrain_arr, channel_axis=0)

        rain_hist = rec["rain"][start:end_in][:, None, :, :]            # [T, 1, H, W]
        target = rec["rain"][target_idx : target_idx + 1][:, None, :, :]  # [1, 1, H, W]
        valid_mask = rec["rain_valid"][start:end_in][:, None, :, :]     # [T, 1, H, W]
        target_mask = rec["rain_valid"][target_idx : target_idx + 1][:, None, :, :]  # [1, 1, H, W]
        kerala_mask = (rec["kerala_mask"][None, None, :, :] * target_mask).astype(np.float32)  # [1, 1, H, W]

        # Day D+1 physics budget fields go strictly into physical_vars, NEVER into model inputs
        pvars = {
            "E": torch.from_numpy(rec["E"][target_idx : target_idx + 1].copy()),          # [1, H, W]
            "div_f": torch.from_numpy(rec["div_f"][target_idx : target_idx + 1].copy()),  # [1, H, W]
            "dw_dt": torch.from_numpy(rec["dw_dt"][target_idx : target_idx + 1].copy()),  # [1, H, W]
        }

        t_meta = encode_temporal_features(rec["times"][start : end_in + 1])
        return {
            "atmosphere": torch.from_numpy(np.nan_to_num(atm_win, nan=0.0).astype(np.float32)),
            "terrain": torch.from_numpy(np.nan_to_num(terrain_arr, nan=0.0).astype(np.float32)),
            "rainfall_history": torch.from_numpy(rain_hist.copy()),
            "target": torch.from_numpy(target.copy()),
            "coordinates": torch.from_numpy(rec["coords"].copy()),
            "valid_mask": torch.from_numpy(valid_mask.copy()),
            "target_mask": torch.from_numpy(target_mask.copy()),
            "kerala_mask": torch.from_numpy(kerala_mask),
            "physical_vars": pvars,
            "time": {
                "input_dates": t_meta["iso"][:-1],
                "target_date": t_meta["iso"][-1],
                "day_of_year": float(t_meta["day_of_year"][-1]),
                "month": int(t_meta["month"][-1]),
                "monsoon_phase": t_meta["monsoon_phase"][-1],
            },
            "metadata": {
                "year": rec["year"],
                "terrain_source": rec["terrain_source"],
                "is_real_observation": True,
                "source_file": rec["path"],
                "units": {"rainfall": "kg m-2 s-1", "E": "kg m-2 s-1", "div_f": "kg m-2 s-1", "dw_dt": "kg m-2 s-1"},
            },
        }
