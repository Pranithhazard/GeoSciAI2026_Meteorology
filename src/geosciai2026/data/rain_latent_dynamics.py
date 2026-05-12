from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset


@dataclass(slots=True)
class RainLatentCache:
    mu: np.ndarray
    logvar: np.ndarray
    z_hr: np.ndarray
    y_hr: np.ndarray
    year: np.ndarray
    timestep: np.ndarray

    @property
    def latent_shape(self) -> tuple[int, int, int]:
        return tuple(int(v) for v in self.mu.shape[1:])


def save_rain_latent_cache(path: str | Path, cache: RainLatentCache) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        mu=cache.mu.astype(np.float32, copy=False),
        logvar=cache.logvar.astype(np.float32, copy=False),
        z_hr=cache.z_hr.astype(np.float32, copy=False),
        y_hr=cache.y_hr.astype(np.float32, copy=False),
        year=cache.year.astype(np.int64, copy=False),
        timestep=cache.timestep.astype(np.int64, copy=False),
    )


def load_rain_latent_cache(path: str | Path) -> RainLatentCache:
    with np.load(path) as data:
        return RainLatentCache(
            mu=data["mu"].astype(np.float32, copy=False),
            logvar=data["logvar"].astype(np.float32, copy=False),
            z_hr=data["z_hr"].astype(np.float32, copy=False),
            y_hr=data["y_hr"].astype(np.float32, copy=False),
            year=data["year"].astype(np.int64, copy=False),
            timestep=data["timestep"].astype(np.int64, copy=False),
        )


def cache_path_for_split(config: dict[str, Any], split: str, *, root: Path) -> Path:
    cache_cfg = config.get("cache", {})
    cache_dir = Path(cache_cfg.get("cache_dir", "work/experiments/rain_latent_dynamics_a5/cache"))
    if not cache_dir.is_absolute():
        cache_dir = root / cache_dir
    return cache_dir / f"{split}.npz"


def valid_window_target_indices(cache: RainLatentCache, history_length: int) -> np.ndarray:
    history_length = int(history_length)
    indices: list[int] = []
    for target_index in range(history_length, cache.mu.shape[0]):
        start = target_index - history_length
        years = cache.year[start : target_index + 1]
        timesteps = cache.timestep[start : target_index + 1]
        if not np.all(years == years[-1]):
            continue
        expected = np.arange(timesteps[0], timesteps[0] + history_length + 1)
        if np.array_equal(timesteps, expected):
            indices.append(target_index)
    return np.asarray(indices, dtype=np.int64)


class RainLatentWindowDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, cache: RainLatentCache, *, history_length: int) -> None:
        self.cache = cache
        self.history_length = int(history_length)
        self.target_indices = valid_window_target_indices(cache, self.history_length)

    def __len__(self) -> int:
        return int(self.target_indices.shape[0])

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        target_index = int(self.target_indices[index])
        start = target_index - self.history_length
        return {
            "history": torch.from_numpy(self.cache.mu[start:target_index]),
            "target": torch.from_numpy(self.cache.mu[target_index]),
            "target_logvar": torch.from_numpy(self.cache.logvar[target_index]),
            "z_hr": torch.from_numpy(self.cache.z_hr[target_index]),
            "y_hr": torch.from_numpy(self.cache.y_hr[target_index]),
            "year": torch.tensor(int(self.cache.year[target_index]), dtype=torch.long),
            "timestep": torch.tensor(int(self.cache.timestep[target_index]), dtype=torch.long),
            "target_index": torch.tensor(target_index, dtype=torch.long),
        }


def load_rain_latent_window_datasets(
    config: dict[str, Any],
    *,
    root: Path,
) -> tuple[dict[str, RainLatentCache], dict[str, RainLatentWindowDataset]]:
    history_length = int(config["model"].get("history_length", 8))
    caches = {
        split: load_rain_latent_cache(cache_path_for_split(config, split, root=root))
        for split in ("train", "val", "val_jja")
        if cache_path_for_split(config, split, root=root).exists()
    }
    datasets = {
        split: RainLatentWindowDataset(cache, history_length=history_length)
        for split, cache in caches.items()
    }
    return caches, datasets
