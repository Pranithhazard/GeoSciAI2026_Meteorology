from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import DEFAULT_TRAIN_YEARS, DEFAULT_VAL_YEAR, JJA_1998_SLICE
from .io import LoadedGeoSciData, load_geosciai_data
from .normalization import (
    NormalizationStats,
    compute_normalization_stats,
    normalize_hr_topography,
)
from .splits import SampleRef, build_split_manifests


@dataclass(slots=True)
class HrRainAutoencoderTensors:
    x_hr_rain: torch.Tensor
    z_hr: torch.Tensor
    wet_target: torch.Tensor
    amount_target_log: torch.Tensor
    years: torch.Tensor
    timesteps: torch.Tensor
    hr_max_rain: torch.Tensor


class HrRainAutoencoderDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, tensors: HrRainAutoencoderTensors) -> None:
        self.x_hr_rain = tensors.x_hr_rain
        self.z_hr = tensors.z_hr
        self.wet_target = tensors.wet_target
        self.amount_target_log = tensors.amount_target_log
        self.years = tensors.years
        self.timesteps = tensors.timesteps
        self.hr_max_rain = tensors.hr_max_rain

    def __len__(self) -> int:
        return int(self.x_hr_rain.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "x_hr_rain": self.x_hr_rain[index],
            "z_hr": self.z_hr[index],
            "wet_target": self.wet_target[index],
            "amount_target_log": self.amount_target_log[index],
            "year": self.years[index],
            "timestep": self.timesteps[index],
            "hr_max_rain": self.hr_max_rain[index],
        }


def build_hr_rain_autoencoder_tensors(
    loaded: LoadedGeoSciData,
    stats: NormalizationStats,
    refs: list[SampleRef],
    *,
    wet_threshold: float = 0.1,
) -> HrRainAutoencoderTensors:
    sample_count = len(refs)
    x_hr_rain = np.empty((sample_count, 1, 50, 50), dtype=np.float32)
    wet_target = np.empty((sample_count, 1, 50, 50), dtype=np.float32)
    amount_target_log = np.empty((sample_count, 1, 50, 50), dtype=np.float32)
    years = np.empty(sample_count, dtype=np.int64)
    timesteps = np.empty(sample_count, dtype=np.int64)
    hr_max_rain = np.empty(sample_count, dtype=np.float32)

    topo = normalize_hr_topography(loaded.hr_topography, stats).astype(np.float32, copy=False)
    z_hr = np.repeat(topo[None, None, :, :], sample_count, axis=0)

    for index, ref in enumerate(refs):
        rain = loaded.hr_by_year[ref.year]["rain"][ref.timestep].astype(np.float32, copy=False)
        x_hr_rain[index, 0] = rain
        wet_target[index, 0] = (rain >= wet_threshold).astype(np.float32, copy=False)
        amount_target_log[index, 0] = np.log1p(rain)
        years[index] = ref.year
        timesteps[index] = ref.timestep
        hr_max_rain[index] = float(rain.max())

    return HrRainAutoencoderTensors(
        x_hr_rain=torch.from_numpy(x_hr_rain),
        z_hr=torch.from_numpy(z_hr),
        wet_target=torch.from_numpy(wet_target),
        amount_target_log=torch.from_numpy(amount_target_log),
        years=torch.from_numpy(years),
        timesteps=torch.from_numpy(timesteps),
        hr_max_rain=torch.from_numpy(hr_max_rain),
    )


def prepare_hr_rain_autoencoder_datasets(
    config: dict[str, object],
    *,
    root: Path,
) -> tuple[
    LoadedGeoSciData,
    dict[str, list[SampleRef]],
    NormalizationStats,
    dict[str, HrRainAutoencoderDataset],
]:
    paths_cfg = config["paths"]
    split_cfg = config["split"]
    data_cfg = config.get("data", {})
    wet_threshold = float(data_cfg.get("wet_threshold", 0.1))

    data_root = Path(paths_cfg["data_root"])
    if not data_root.is_absolute():
        data_root = root / data_root

    train_years = tuple(split_cfg.get("train_years", DEFAULT_TRAIN_YEARS))
    val_year = int(split_cfg.get("val_year", DEFAULT_VAL_YEAR))
    jja_slice = slice(
        split_cfg.get("jja_start", JJA_1998_SLICE.start),
        split_cfg.get("jja_stop", JJA_1998_SLICE.stop),
    )

    loaded = load_geosciai_data(data_root, include_hidden_eval=False)
    manifests = build_split_manifests(
        loaded,
        train_years=train_years,
        val_year=val_year,
        jja_slice=jja_slice,
        temporal_window=1,
    )
    stats = compute_normalization_stats(loaded, train_years=train_years)

    datasets = {
        name: HrRainAutoencoderDataset(
            build_hr_rain_autoencoder_tensors(
                loaded,
                stats,
                refs,
                wet_threshold=wet_threshold,
            )
        )
        for name, refs in manifests.items()
        if name != "hidden_eval"
    }
    return loaded, manifests, stats, datasets
