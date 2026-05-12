from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, WeightedRandomSampler

from .constants import LR_DYNAMIC_VARS
from .io import LoadedGeoSciData, load_geosciai_data
from .lr_meteorology_autoencoder import DEFAULT_LR_MET_DYNAMIC_VARS, validate_lr_met_dynamic_vars
from .normalization import (
    NormalizationStats,
    compute_normalization_stats,
    normalize_lr_dynamic,
    normalize_lr_topography,
)
from .rain_latent_dynamics import RainLatentCache, cache_path_for_split, load_rain_latent_cache


@dataclass(slots=True)
class LatentTargetStats:
    mean: float
    std: float

    def to_dict(self) -> dict[str, float]:
        return {"mean": float(self.mean), "std": float(self.std)}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> LatentTargetStats:
        return cls(mean=float(payload["mean"]), std=max(float(payload["std"]), 1.0e-6))


@dataclass(slots=True)
class LatentDownscalingInputs:
    met: np.ndarray
    z_lr: np.ndarray
    dynamic_vars: tuple[str, ...]


def _resolve_repo_relative_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def dynamic_vars_from_config(config: dict[str, Any]) -> tuple[str, ...]:
    data_cfg = config.get("data", {})
    dynamic_vars = data_cfg.get("dynamic_vars", DEFAULT_LR_MET_DYNAMIC_VARS)
    if bool(data_cfg.get("include_lr_rain", False)) and "rain" not in dynamic_vars:
        dynamic_vars = ("rain", *tuple(dynamic_vars))
    return validate_lr_met_dynamic_vars(dynamic_vars)


def compute_latent_target_stats(cache: RainLatentCache) -> LatentTargetStats:
    mean = float(cache.mu.mean())
    std = max(float(cache.mu.std()), 1.0e-6)
    return LatentTargetStats(mean=mean, std=std)


def compute_normalized_latent_abs_threshold(
    cache: RainLatentCache,
    stats: LatentTargetStats,
    *,
    quantile: float = 0.95,
) -> float:
    latent_norm = normalize_latent(cache.mu, stats)
    return float(np.quantile(np.abs(latent_norm), float(quantile)))


def normalize_latent(latent: np.ndarray, stats: LatentTargetStats) -> np.ndarray:
    return ((latent - stats.mean) / stats.std).astype(np.float32, copy=False)


def denormalize_latent_tensor(latent_norm: torch.Tensor, stats: LatentTargetStats) -> torch.Tensor:
    return latent_norm * float(stats.std) + float(stats.mean)


def build_latent_downscaling_inputs_for_cache(
    cache: RainLatentCache,
    loaded: LoadedGeoSciData,
    stats: NormalizationStats,
    *,
    dynamic_vars: tuple[str, ...],
) -> LatentDownscalingInputs:
    dynamic_vars = validate_lr_met_dynamic_vars(dynamic_vars)
    met = np.empty((cache.mu.shape[0], len(dynamic_vars), 10, 10), dtype=np.float32)
    for index, (year, timestep) in enumerate(zip(cache.year, cache.timestep, strict=True)):
        for channel, var in enumerate(dynamic_vars):
            if var not in LR_DYNAMIC_VARS:
                raise ValueError(f"Unknown LR dynamic variable: {var}")
            array = loaded.lr_dynamic_by_year[int(year)][var][int(timestep)]
            met[index, channel] = normalize_lr_dynamic(var, array, stats)

    topo = normalize_lr_topography(loaded.lr_topography, stats).astype(np.float32, copy=False)
    z_lr = np.repeat(topo[None, None, :, :], cache.mu.shape[0], axis=0)
    return LatentDownscalingInputs(met=met, z_lr=z_lr, dynamic_vars=dynamic_vars)


def valid_condition_target_indices(cache: RainLatentCache, history_length: int) -> np.ndarray:
    history_length = int(history_length)
    if history_length <= 0:
        raise ValueError("history_length must be positive")
    indices: list[int] = []
    for target_index in range(history_length - 1, cache.mu.shape[0]):
        start = target_index - history_length + 1
        years = cache.year[start : target_index + 1]
        timesteps = cache.timestep[start : target_index + 1]
        if not np.all(years == years[-1]):
            continue
        expected = np.arange(timesteps[0], timesteps[0] + history_length)
        if np.array_equal(timesteps, expected):
            indices.append(target_index)
    return np.asarray(indices, dtype=np.int64)


def compute_rain_mass_threshold(cache: RainLatentCache, *, quantile: float = 0.75) -> float:
    rain_mass = cache.y_hr.reshape(cache.y_hr.shape[0], -1).sum(axis=1)
    return float(np.quantile(rain_mass, float(quantile)))


def active_mask_for_cache(cache: RainLatentCache, *, threshold: float) -> np.ndarray:
    rain_mass = cache.y_hr.reshape(cache.y_hr.shape[0], -1).sum(axis=1)
    return rain_mass >= float(threshold)


class LatentDownscalingDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        cache: RainLatentCache,
        inputs: LatentDownscalingInputs,
        *,
        history_length: int,
        latent_stats: LatentTargetStats,
        include_topography: bool = True,
        event_threshold: float | None = None,
    ) -> None:
        self.cache = cache
        self.inputs = inputs
        self.history_length = int(history_length)
        self.latent_stats = latent_stats
        self.include_topography = bool(include_topography)
        self.target_indices = valid_condition_target_indices(cache, self.history_length)
        self.event_threshold = event_threshold
        if event_threshold is None:
            self.active_by_cache_index = np.ones(cache.mu.shape[0], dtype=bool)
        else:
            self.active_by_cache_index = active_mask_for_cache(
                cache,
                threshold=float(event_threshold),
            )

    def __len__(self) -> int:
        return int(self.target_indices.shape[0])

    @property
    def active_mask(self) -> np.ndarray:
        return self.active_by_cache_index[self.target_indices]

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        target_index = int(self.target_indices[index])
        start = target_index - self.history_length + 1
        met_history = self.inputs.met[start : target_index + 1].reshape(
            self.history_length * self.inputs.met.shape[1],
            10,
            10,
        )
        if self.include_topography:
            condition = np.concatenate([met_history, self.inputs.z_lr[target_index]], axis=0)
        else:
            condition = met_history

        target = self.cache.mu[target_index]
        return {
            "condition": torch.from_numpy(condition.astype(np.float32, copy=False)),
            "target": torch.from_numpy(target.astype(np.float32, copy=False)),
            "target_norm": torch.from_numpy(normalize_latent(target, self.latent_stats)),
            "target_logvar": torch.from_numpy(self.cache.logvar[target_index]),
            "z_hr": torch.from_numpy(self.cache.z_hr[target_index]),
            "z_lr": torch.from_numpy(self.inputs.z_lr[target_index]),
            "y_hr": torch.from_numpy(self.cache.y_hr[target_index]),
            "year": torch.tensor(int(self.cache.year[target_index]), dtype=torch.long),
            "timestep": torch.tensor(int(self.cache.timestep[target_index]), dtype=torch.long),
            "target_index": torch.tensor(target_index, dtype=torch.long),
            "active": torch.tensor(bool(self.active_by_cache_index[target_index])),
        }


def make_event_balanced_sampler(
    dataset: LatentDownscalingDataset,
    *,
    event_fraction: float = 0.5,
) -> WeightedRandomSampler:
    active = dataset.active_mask
    weights = np.ones(len(dataset), dtype=np.float64)
    active_count = int(active.sum())
    inactive_count = int((~active).sum())
    if active_count > 0 and inactive_count > 0:
        event_fraction = float(np.clip(event_fraction, 0.0, 1.0))
        weights[active] = event_fraction / active_count
        weights[~active] = (1.0 - event_fraction) / inactive_count
    weights = weights / max(float(weights.sum()), 1.0e-12)
    return WeightedRandomSampler(
        torch.as_tensor(weights, dtype=torch.double),
        num_samples=len(dataset),
        replacement=True,
    )


def load_latent_downscaling_datasets(
    config: dict[str, Any],
    *,
    root: Path,
) -> tuple[dict[str, RainLatentCache], dict[str, LatentDownscalingDataset], dict[str, Any]]:
    paths_cfg = config["paths"]
    split_cfg = config["split"]
    data_cfg = config.get("data", {})
    model_cfg = config["model"]

    train_years = tuple(int(v) for v in split_cfg.get("train_years", [1994, 1995, 1996, 1997]))
    dynamic_vars = dynamic_vars_from_config(config)
    history_length = int(model_cfg.get("condition_history_length", 1))
    include_topography = bool(data_cfg.get("include_lr_topography", True))

    data_root = _resolve_repo_relative_path(root, str(paths_cfg["data_root"]))
    loaded = load_geosciai_data(data_root, include_hidden_eval=False)
    lr_stats = compute_normalization_stats(loaded, train_years=train_years)
    caches = {
        split: load_rain_latent_cache(cache_path_for_split(config, split, root=root))
        for split in ("train", "val", "val_jja")
        if cache_path_for_split(config, split, root=root).exists()
    }
    if "train" not in caches:
        raise FileNotFoundError(
            "A5 rain latent train cache is required. "
            "Run shellscripts/rain_latent_dynamics/cache.sh."
        )

    latent_stats = compute_latent_target_stats(caches["train"])
    tail_quantile = float(config.get("tail_metrics", {}).get("quantile", 0.95))
    tail_abs_threshold = compute_normalized_latent_abs_threshold(
        caches["train"],
        latent_stats,
        quantile=tail_quantile,
    )
    event_cfg = config.get("event_sampling", {})
    event_threshold = compute_rain_mass_threshold(
        caches["train"],
        quantile=float(event_cfg.get("threshold_quantile", 0.75)),
    )

    datasets: dict[str, LatentDownscalingDataset] = {}
    for split, cache in caches.items():
        inputs = build_latent_downscaling_inputs_for_cache(
            cache,
            loaded,
            lr_stats,
            dynamic_vars=dynamic_vars,
        )
        datasets[split] = LatentDownscalingDataset(
            cache,
            inputs,
            history_length=history_length,
            latent_stats=latent_stats,
            include_topography=include_topography,
            event_threshold=event_threshold,
        )

    metadata = {
        "dynamic_vars": dynamic_vars,
        "include_lr_topography": include_topography,
        "include_lr_rain": bool(data_cfg.get("include_lr_rain", False)),
        "condition_history_length": history_length,
        "input_channels": history_length * len(dynamic_vars) + int(include_topography),
        "latent_target_stats": latent_stats.to_dict(),
        "tail_quantile": tail_quantile,
        "tail_abs_threshold": tail_abs_threshold,
        "event_threshold": event_threshold,
        "event_fraction": float(event_cfg.get("event_fraction", 0.5)),
        "train_active_count": int(datasets["train"].active_mask.sum()),
        "train_window_count": len(datasets["train"]),
    }
    return caches, datasets, metadata
