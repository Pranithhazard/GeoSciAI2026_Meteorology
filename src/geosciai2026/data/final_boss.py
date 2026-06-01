from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .constants import DEFAULT_TRAIN_YEARS, DEFAULT_VAL_YEAR, JJA_1998_SLICE, LR_DYNAMIC_VARS
from .io import LoadedGeoSciData, load_geosciai_data
from .normalization import (
    NormalizationStats,
    compute_normalization_stats,
    normalize_hr_topography,
    normalize_lr_dynamic,
    normalize_lr_topography,
)
from .splits import SampleRef, build_split_manifests


@dataclass(slots=True)
class RainTransformStats:
    mean: float
    std: float

    def to_dict(self) -> dict[str, float]:
        return {"mean": float(self.mean), "std": float(self.std)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RainTransformStats:
        return cls(mean=float(payload["mean"]), std=max(float(payload["std"]), 1.0e-6))


@dataclass(slots=True)
class LatentStats:
    mean: float
    std: float

    def to_dict(self) -> dict[str, float]:
        return {"mean": float(self.mean), "std": float(self.std)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LatentStats:
        return cls(mean=float(payload["mean"]), std=max(float(payload["std"]), 1.0e-6))


@dataclass(slots=True)
class FinalBossAutoencoderTensors:
    x_lograin_norm: torch.Tensor
    y_hr: torch.Tensor
    z_hr: torch.Tensor
    year: torch.Tensor
    timestep: torch.Tensor
    rain_mass: torch.Tensor
    hr_max_rain: torch.Tensor


class FinalBossAutoencoderDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, tensors: FinalBossAutoencoderTensors) -> None:
        self.tensors = tensors

    def __len__(self) -> int:
        return int(self.tensors.x_lograin_norm.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "x_lograin_norm": self.tensors.x_lograin_norm[index],
            "y_hr": self.tensors.y_hr[index],
            "z_hr": self.tensors.z_hr[index],
            "year": self.tensors.year[index],
            "timestep": self.tensors.timestep[index],
            "rain_mass": self.tensors.rain_mass[index],
            "hr_max_rain": self.tensors.hr_max_rain[index],
        }


@dataclass(slots=True)
class FinalBossLatentCache:
    z_hr: np.ndarray
    z_lr_anchor: np.ndarray
    condition: np.ndarray
    z_topography_hr: np.ndarray
    y_hr: np.ndarray
    year: np.ndarray
    timestep: np.ndarray
    rain_mass: np.ndarray

    @property
    def latent_shape(self) -> tuple[int, ...]:
        return tuple(int(v) for v in self.z_hr.shape[1:])


class FinalBossLatentDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        cache: FinalBossLatentCache,
        *,
        latent_stats: LatentStats,
        event_weight_gamma: float = 1.0,
        event_weight_max: float = 4.0,
    ) -> None:
        self.cache = cache
        self.latent_stats = latent_stats
        mass = np.log1p(cache.rain_mass.astype(np.float32, copy=False))
        mass_mean = float(mass.mean())
        mass_std = max(float(mass.std()), 1.0e-6)
        weight = 1.0 + float(event_weight_gamma) * np.maximum((mass - mass_mean) / mass_std, 0.0)
        self.event_weight = np.clip(weight, 1.0, float(event_weight_max)).astype(np.float32)

    def __len__(self) -> int:
        return int(self.cache.z_hr.shape[0])

    def _normalize_latent(self, latent: np.ndarray) -> np.ndarray:
        return ((latent - self.latent_stats.mean) / self.latent_stats.std).astype(
            np.float32,
            copy=False,
        )

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "condition": torch.from_numpy(self.cache.condition[index]),
            "target": torch.from_numpy(self.cache.z_hr[index]),
            "target_norm": torch.from_numpy(self._normalize_latent(self.cache.z_hr[index])),
            "lr_anchor": torch.from_numpy(self.cache.z_lr_anchor[index]),
            "lr_anchor_norm": torch.from_numpy(
                self._normalize_latent(self.cache.z_lr_anchor[index])
            ),
            "z_hr": torch.from_numpy(self.cache.z_topography_hr[index]),
            "y_hr": torch.from_numpy(self.cache.y_hr[index]),
            "year": torch.tensor(int(self.cache.year[index]), dtype=torch.long),
            "timestep": torch.tensor(int(self.cache.timestep[index]), dtype=torch.long),
            "rain_mass": torch.tensor(float(self.cache.rain_mass[index]), dtype=torch.float32),
            "event_weight": torch.tensor(float(self.event_weight[index]), dtype=torch.float32),
        }


def normalize_lograin_np(rain: np.ndarray, stats: RainTransformStats) -> np.ndarray:
    return ((np.log1p(rain) - stats.mean) / stats.std).astype(np.float32, copy=False)


def denormalize_lograin_tensor(
    normalized: torch.Tensor,
    stats: RainTransformStats,
) -> torch.Tensor:
    return torch.expm1(normalized * float(stats.std) + float(stats.mean)).clamp_min(0.0)


def denormalize_latent_tensor(latent_norm: torch.Tensor, stats: LatentStats) -> torch.Tensor:
    return latent_norm * float(stats.std) + float(stats.mean)


def compute_rain_transform_stats(
    loaded: LoadedGeoSciData,
    *,
    train_years: tuple[int, ...],
) -> RainTransformStats:
    pieces = [np.log1p(loaded.hr_by_year[year]["rain"]) for year in train_years]
    merged = np.concatenate(pieces, axis=0).astype(np.float32, copy=False)
    return RainTransformStats(mean=float(merged.mean()), std=max(float(merged.std()), 1.0e-6))


def build_final_boss_autoencoder_tensors(
    loaded: LoadedGeoSciData,
    norm_stats: NormalizationStats,
    rain_stats: RainTransformStats,
    refs: list[SampleRef],
) -> FinalBossAutoencoderTensors:
    sample_count = len(refs)
    y_hr = np.empty((sample_count, 1, 50, 50), dtype=np.float32)
    x_lograin_norm = np.empty_like(y_hr)
    year = np.empty(sample_count, dtype=np.int64)
    timestep = np.empty(sample_count, dtype=np.int64)
    rain_mass = np.empty(sample_count, dtype=np.float32)
    hr_max_rain = np.empty(sample_count, dtype=np.float32)
    topo = normalize_hr_topography(loaded.hr_topography, norm_stats).astype(np.float32, copy=False)
    z_hr = np.repeat(topo[None, None, :, :], sample_count, axis=0)

    for index, ref in enumerate(refs):
        rain = loaded.hr_by_year[ref.year]["rain"][ref.timestep].astype(np.float32, copy=False)
        y_hr[index, 0] = rain
        x_lograin_norm[index, 0] = normalize_lograin_np(rain, rain_stats)
        year[index] = ref.year
        timestep[index] = ref.timestep
        rain_mass[index] = float(rain.sum())
        hr_max_rain[index] = float(rain.max())

    return FinalBossAutoencoderTensors(
        x_lograin_norm=torch.from_numpy(x_lograin_norm),
        y_hr=torch.from_numpy(y_hr),
        z_hr=torch.from_numpy(z_hr),
        year=torch.from_numpy(year),
        timestep=torch.from_numpy(timestep),
        rain_mass=torch.from_numpy(rain_mass),
        hr_max_rain=torch.from_numpy(hr_max_rain),
    )


def prepare_final_boss_autoencoder_datasets(
    config: dict[str, Any],
    *,
    root: Path,
) -> tuple[
    LoadedGeoSciData,
    dict[str, list[SampleRef]],
    NormalizationStats,
    RainTransformStats,
    dict[str, FinalBossAutoencoderDataset],
]:
    paths_cfg = config["paths"]
    split_cfg = config["split"]
    data_root = Path(paths_cfg["data_root"])
    if not data_root.is_absolute():
        data_root = root / data_root
    train_years = tuple(int(v) for v in split_cfg.get("train_years", DEFAULT_TRAIN_YEARS))
    val_year = int(split_cfg.get("val_year", DEFAULT_VAL_YEAR))
    jja_slice = slice(
        int(split_cfg.get("jja_start", JJA_1998_SLICE.start)),
        int(split_cfg.get("jja_stop", JJA_1998_SLICE.stop)),
    )
    loaded = load_geosciai_data(data_root, include_hidden_eval=False)
    manifests = build_split_manifests(
        loaded,
        train_years=train_years,
        val_year=val_year,
        jja_slice=jja_slice,
        temporal_window=1,
    )
    norm_stats = compute_normalization_stats(loaded, train_years=train_years)
    rain_stats = compute_rain_transform_stats(loaded, train_years=train_years)
    datasets = {
        name: FinalBossAutoencoderDataset(
            build_final_boss_autoencoder_tensors(loaded, norm_stats, rain_stats, refs)
        )
        for name, refs in manifests.items()
        if name != "hidden_eval"
    }
    return loaded, manifests, norm_stats, rain_stats, datasets


def final_boss_dynamic_vars(config: dict[str, Any]) -> tuple[str, ...]:
    data_cfg = config.get("data", {})
    dynamic_vars = tuple(data_cfg.get("dynamic_vars", LR_DYNAMIC_VARS))
    for var in dynamic_vars:
        if var not in LR_DYNAMIC_VARS:
            raise ValueError(f"Unknown LR dynamic variable: {var}")
    return dynamic_vars


def build_condition_for_refs(
    loaded: LoadedGeoSciData,
    stats: NormalizationStats,
    refs: list[SampleRef],
    *,
    dynamic_vars: tuple[str, ...],
    include_lr_topography: bool = True,
) -> np.ndarray:
    channel_count = len(dynamic_vars) + int(include_lr_topography)
    condition = np.empty((len(refs), channel_count, 10, 10), dtype=np.float32)
    topo = normalize_lr_topography(loaded.lr_topography, stats).astype(np.float32, copy=False)
    for index, ref in enumerate(refs):
        channel = 0
        for var in dynamic_vars:
            condition[index, channel] = normalize_lr_dynamic(
                var,
                loaded.lr_dynamic_by_year[ref.year][var][ref.timestep],
                stats,
            )
            channel += 1
        if include_lr_topography:
            condition[index, channel] = topo
    return condition


def compute_latent_stats(cache: FinalBossLatentCache) -> LatentStats:
    return LatentStats(mean=float(cache.z_hr.mean()), std=max(float(cache.z_hr.std()), 1.0e-6))


def save_final_boss_latent_cache(path: str | Path, cache: FinalBossLatentCache) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **asdict(cache))


def load_final_boss_latent_cache(path: str | Path) -> FinalBossLatentCache:
    with np.load(path) as payload:
        return FinalBossLatentCache(
            z_hr=payload["z_hr"].astype(np.float32, copy=False),
            z_lr_anchor=payload["z_lr_anchor"].astype(np.float32, copy=False),
            condition=payload["condition"].astype(np.float32, copy=False),
            z_topography_hr=payload["z_topography_hr"].astype(np.float32, copy=False),
            y_hr=payload["y_hr"].astype(np.float32, copy=False),
            year=payload["year"].astype(np.int64, copy=False),
            timestep=payload["timestep"].astype(np.int64, copy=False),
            rain_mass=payload["rain_mass"].astype(np.float32, copy=False),
        )


def cache_path_for_final_boss_split(config: dict[str, Any], split: str, *, root: Path) -> Path:
    cache_dir = Path(config.get("cache", {}).get("cache_dir", "work/experiments/final_boss/cache"))
    if not cache_dir.is_absolute():
        cache_dir = root / cache_dir
    return cache_dir / f"{split}.npz"


def load_final_boss_latent_datasets(
    config: dict[str, Any],
    *,
    root: Path,
) -> tuple[dict[str, FinalBossLatentCache], dict[str, FinalBossLatentDataset], dict[str, Any]]:
    caches = {
        split: load_final_boss_latent_cache(
            cache_path_for_final_boss_split(config, split, root=root)
        )
        for split in ("train", "val", "val_jja")
        if cache_path_for_final_boss_split(config, split, root=root).exists()
    }
    if "train" not in caches:
        raise FileNotFoundError("Final-boss latent train cache is required.")
    latent_stats = compute_latent_stats(caches["train"])
    training_cfg = config.get("training", {})
    datasets = {
        split: FinalBossLatentDataset(
            cache,
            latent_stats=latent_stats,
            event_weight_gamma=float(training_cfg.get("event_weight_gamma", 1.0)),
            event_weight_max=float(training_cfg.get("event_weight_max", 4.0)),
        )
        for split, cache in caches.items()
    }
    metadata = {
        "latent_stats": latent_stats.to_dict(),
        "latent_shape": list(caches["train"].latent_shape),
        "input_channels": int(caches["train"].condition.shape[1]),
        "train_count": int(caches["train"].z_hr.shape[0]),
    }
    return caches, datasets, metadata


def make_final_boss_event_sampler(dataset: FinalBossLatentDataset) -> WeightedRandomSampler:
    weights = torch.as_tensor(dataset.event_weight, dtype=torch.double)
    weights = weights / torch.clamp(weights.sum(), min=1.0e-12)
    return WeightedRandomSampler(weights, num_samples=len(dataset), replacement=True)
