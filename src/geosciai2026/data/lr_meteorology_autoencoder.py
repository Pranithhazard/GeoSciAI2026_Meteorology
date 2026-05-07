from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .constants import (
    DEFAULT_TRAIN_YEARS,
    DEFAULT_VAL_YEAR,
    JJA_1998_SLICE,
    LR_DYNAMIC_VARS,
)
from .io import LoadedGeoSciData, load_geosciai_data
from .normalization import (
    NormalizationStats,
    compute_normalization_stats,
    normalize_lr_dynamic,
    normalize_lr_topography,
)
from .splits import SampleRef, build_split_manifests

DEFAULT_LR_MET_DYNAMIC_VARS: tuple[str, ...] = (
    "temp",
    "slp",
    "ua850",
    "va850",
    "ta850",
    "hus850",
)


@dataclass(slots=True)
class LRMeteorologyAutoencoderTensors:
    x_lr_met: torch.Tensor
    z_lr: torch.Tensor
    years: torch.Tensor
    timesteps: torch.Tensor
    dynamic_vars: tuple[str, ...]


class LRMeteorologyAutoencoderDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, tensors: LRMeteorologyAutoencoderTensors) -> None:
        self.x_lr_met = tensors.x_lr_met
        self.z_lr = tensors.z_lr
        self.years = tensors.years
        self.timesteps = tensors.timesteps
        self.dynamic_vars = tensors.dynamic_vars

    def __len__(self) -> int:
        return int(self.x_lr_met.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "x_lr_met": self.x_lr_met[index],
            "z_lr": self.z_lr[index],
            "year": self.years[index],
            "timestep": self.timesteps[index],
        }


def validate_lr_met_dynamic_vars(dynamic_vars: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    names = tuple(str(name) for name in dynamic_vars)
    if not names:
        raise ValueError("At least one LR meteorology dynamic variable is required")
    unknown = [name for name in names if name not in LR_DYNAMIC_VARS]
    if unknown:
        raise ValueError(f"Unknown LR dynamic variables: {unknown}")
    return names


def build_lr_meteorology_autoencoder_tensors(
    loaded: LoadedGeoSciData,
    stats: NormalizationStats,
    refs: list[SampleRef],
    *,
    dynamic_vars: tuple[str, ...] = DEFAULT_LR_MET_DYNAMIC_VARS,
) -> LRMeteorologyAutoencoderTensors:
    dynamic_vars = validate_lr_met_dynamic_vars(dynamic_vars)
    sample_count = len(refs)
    channel_count = len(dynamic_vars)
    x_lr_met = np.empty((sample_count, channel_count, 10, 10), dtype=np.float32)
    years = np.empty(sample_count, dtype=np.int64)
    timesteps = np.empty(sample_count, dtype=np.int64)

    topo = normalize_lr_topography(loaded.lr_topography, stats).astype(np.float32, copy=False)
    z_lr = np.repeat(topo[None, None, :, :], sample_count, axis=0)

    for index, ref in enumerate(refs):
        years[index] = ref.year
        timesteps[index] = ref.timestep
        for channel, var in enumerate(dynamic_vars):
            array = loaded.lr_dynamic_by_year[ref.year][var][ref.timestep]
            x_lr_met[index, channel] = normalize_lr_dynamic(var, array, stats)

    return LRMeteorologyAutoencoderTensors(
        x_lr_met=torch.from_numpy(x_lr_met),
        z_lr=torch.from_numpy(z_lr),
        years=torch.from_numpy(years),
        timesteps=torch.from_numpy(timesteps),
        dynamic_vars=dynamic_vars,
    )


def prepare_lr_meteorology_autoencoder_datasets(
    config: dict[str, object],
    *,
    root: Path,
) -> tuple[
    LoadedGeoSciData,
    dict[str, list[SampleRef]],
    NormalizationStats,
    dict[str, LRMeteorologyAutoencoderDataset],
]:
    paths_cfg = config["paths"]
    split_cfg = config["split"]
    data_cfg = config.get("data", {})
    dynamic_vars = validate_lr_met_dynamic_vars(
        data_cfg.get("dynamic_vars", DEFAULT_LR_MET_DYNAMIC_VARS)
    )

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
        name: LRMeteorologyAutoencoderDataset(
            build_lr_meteorology_autoencoder_tensors(
                loaded,
                stats,
                refs,
                dynamic_vars=dynamic_vars,
            )
        )
        for name, refs in manifests.items()
        if name != "hidden_eval"
    }
    return loaded, manifests, stats, datasets
