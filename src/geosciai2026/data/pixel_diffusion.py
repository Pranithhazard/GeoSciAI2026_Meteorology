from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .dataset import GeoSciTensorDataset
from .latent_prior import prepare_latent_prior_datasets


@dataclass(slots=True)
class RainTransformStats:
    lograin_mean: float
    lograin_std: float
    residual_mean: float = 0.0
    residual_std: float = 1.0

    def to_dict(self) -> dict[str, float]:
        return {
            "lograin_mean": float(self.lograin_mean),
            "lograin_std": float(self.lograin_std),
            "residual_mean": float(self.residual_mean),
            "residual_std": float(self.residual_std),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> RainTransformStats:
        return cls(
            lograin_mean=float(payload["lograin_mean"]),
            lograin_std=float(payload["lograin_std"]),
            residual_mean=float(payload.get("residual_mean", 0.0)),
            residual_std=float(payload.get("residual_std", 1.0)),
        )


def _safe_std(value: float) -> float:
    return float(value if value > 1.0e-6 else 1.0)


def compute_lograin_stats(dataset: GeoSciTensorDataset) -> RainTransformStats:
    if dataset.y_hr is None:
        raise ValueError("compute_lograin_stats requires HR rain targets")
    lograin = torch.log1p(dataset.y_hr.float())
    return RainTransformStats(
        lograin_mean=float(lograin.mean().item()),
        lograin_std=_safe_std(float(lograin.std(unbiased=False).item())),
    )


def normalize_lograin(rain: torch.Tensor, stats: RainTransformStats) -> torch.Tensor:
    return (torch.log1p(torch.clamp(rain, min=0.0)) - stats.lograin_mean) / stats.lograin_std


def denormalize_lograin(normalized: torch.Tensor, stats: RainTransformStats) -> torch.Tensor:
    lograin = torch.clamp(normalized * stats.lograin_std + stats.lograin_mean, min=0.0, max=20.0)
    return torch.clamp(torch.expm1(lograin), min=0.0)


def standardize_residual(residual: torch.Tensor, stats: RainTransformStats) -> torch.Tensor:
    return (residual - stats.residual_mean) / max(stats.residual_std, 1.0e-6)


def unstandardize_residual(residual_std: torch.Tensor, stats: RainTransformStats) -> torch.Tensor:
    return residual_std * max(stats.residual_std, 1.0e-6) + stats.residual_mean


def compute_residual_stats_from_cache(cache_path: str | Path) -> dict[str, float]:
    payload = np.load(cache_path)
    residual = payload["target_s"].astype(np.float64) - payload["base_s"].astype(np.float64)
    mean = float(residual.mean())
    std = _safe_std(float(residual.std()))
    return {"residual_mean": mean, "residual_std": std}


def prepare_pixel_diffusion_datasets(
    config: dict[str, Any],
    *,
    root: Path,
) -> tuple[object, dict[str, list[object]], object, dict[str, GeoSciTensorDataset]]:
    return prepare_latent_prior_datasets(config, root=root)


class PixelResidualDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, base_dataset: GeoSciTensorDataset, cache_path: str | Path) -> None:
        self.base_dataset = base_dataset
        payload = np.load(cache_path)
        self.base_s = torch.from_numpy(payload["base_s"].astype(np.float32, copy=False))
        self.target_s = torch.from_numpy(payload["target_s"].astype(np.float32, copy=False))
        if len(self.base_s) != len(base_dataset):
            raise ValueError(
                f"Cache length {len(self.base_s)} does not match dataset length {len(base_dataset)}"
            )

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item = dict(self.base_dataset[index])
        item["base_s"] = self.base_s[index]
        item["target_s"] = self.target_s[index]
        item["residual"] = item["target_s"] - item["base_s"]
        return item


def compute_rain_mass_threshold(
    dataset: GeoSciTensorDataset,
    *,
    top_fraction: float = 0.25,
) -> float:
    if dataset.y_hr is None:
        raise ValueError("compute_rain_mass_threshold requires HR rain targets")
    if not 0.0 < float(top_fraction) < 1.0:
        raise ValueError("top_fraction must be between 0 and 1")
    rain_mass = dataset.y_hr.float().sum(dim=(1, 2, 3))
    quantile = 1.0 - float(top_fraction)
    return float(torch.quantile(rain_mass, quantile).item())


def event_indices_by_rain_mass(
    dataset: GeoSciTensorDataset,
    *,
    threshold: float,
) -> torch.Tensor:
    if dataset.y_hr is None:
        raise ValueError("event_indices_by_rain_mass requires HR rain targets")
    rain_mass = dataset.y_hr.float().sum(dim=(1, 2, 3))
    return torch.nonzero(rain_mass >= float(threshold), as_tuple=False).flatten()


class RainEventDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        base_dataset: GeoSciTensorDataset,
        *,
        threshold: float,
        indices: torch.Tensor | None = None,
    ) -> None:
        self.base_dataset = base_dataset
        if indices is None:
            indices = event_indices_by_rain_mass(base_dataset, threshold=threshold)
        self.indices = indices.detach().cpu().long()
        self.threshold = float(threshold)
        if len(self.indices) == 0:
            raise ValueError("RainEventDataset is empty; relax the event threshold")

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.base_dataset[int(self.indices[index].item())]


def build_rain_event_datasets(
    datasets: dict[str, GeoSciTensorDataset],
    *,
    top_fraction: float = 0.25,
) -> tuple[float, dict[str, RainEventDataset]]:
    threshold = compute_rain_mass_threshold(datasets["train"], top_fraction=top_fraction)
    return threshold, {
        split: RainEventDataset(dataset, threshold=threshold)
        for split, dataset in datasets.items()
        if split in {"train", "val", "val_jja"}
    }
