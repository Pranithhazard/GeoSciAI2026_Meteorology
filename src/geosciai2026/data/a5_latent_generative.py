from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .io import load_geosciai_data
from .latent_downscaling import (
    LatentDownscalingDataset,
    LatentTargetStats,
    _resolve_repo_relative_path,
    load_latent_downscaling_datasets,
)


@dataclass(slots=True)
class A5LatentGenerativeBundle:
    caches: dict[str, Any]
    datasets: dict[str, Dataset]
    metadata: dict[str, Any]


class A5LatentGenerativeDataset(Dataset[dict[str, torch.Tensor]]):
    """Adds physical LR rain to the existing latent-downscaling samples."""

    def __init__(
        self,
        base: LatentDownscalingDataset,
        *,
        lr_rain_by_year: dict[int, np.ndarray],
    ) -> None:
        self.base = base
        self.lr_rain_by_year = lr_rain_by_year

    def __len__(self) -> int:
        return len(self.base)

    @property
    def active_mask(self) -> np.ndarray:
        return self.base.active_mask

    @property
    def target_indices(self) -> np.ndarray:
        return self.base.target_indices

    @property
    def cache(self):
        return self.base.cache

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = dict(self.base[index])
        year = int(sample["year"].item())
        timestep = int(sample["timestep"].item())
        lr_rain = self.lr_rain_by_year[year][timestep]
        sample["lr_rain"] = torch.from_numpy(lr_rain[None].astype(np.float32, copy=False))
        return sample


def load_a5_latent_generative_datasets(
    config: dict[str, Any],
    *,
    root: Path,
) -> A5LatentGenerativeBundle:
    caches, base_datasets, metadata = load_latent_downscaling_datasets(config, root=root)
    data_root = _resolve_repo_relative_path(root, str(config["paths"]["data_root"]))
    loaded = load_geosciai_data(data_root, include_hidden_eval=False)
    datasets = {
        split: A5LatentGenerativeDataset(
            dataset,
            lr_rain_by_year={
                year: variables["rain"] for year, variables in loaded.lr_dynamic_by_year.items()
            },
        )
        for split, dataset in base_datasets.items()
    }
    return A5LatentGenerativeBundle(caches=caches, datasets=datasets, metadata=metadata)


def latent_stats_from_metadata(metadata: dict[str, Any]) -> LatentTargetStats:
    return LatentTargetStats.from_dict(metadata["latent_target_stats"])


@torch.no_grad()
def encode_lr_rain_anchor(
    frozen_backbone,
    lr_rain: torch.Tensor,
    *,
    latent_stats: LatentTargetStats,
    device: torch.device,
) -> torch.Tensor:
    """Encode upsampled physical LR rain into normalized A5-O latent coordinates."""

    lr_rain = lr_rain.to(device, non_blocking=True)
    upsampled = torch.nn.functional.interpolate(
        lr_rain,
        size=(50, 50),
        mode="bilinear",
        align_corners=False,
    )
    mu, _ = frozen_backbone.encode(upsampled)
    return (mu - float(latent_stats.mean)) / float(latent_stats.std)
