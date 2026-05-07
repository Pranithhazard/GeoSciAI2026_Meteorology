from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler

from .dataset import GeoSciTensorDataset


def build_rain_weighted_sampler(
    dataset: GeoSciTensorDataset,
    *,
    thresholds: tuple[float, float, float] = (0.1, 1.0, 10.0),
    target_probs: tuple[float, float, float, float] = (0.10, 0.20, 0.35, 0.35),
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    if dataset.hr_max_rain is None:
        raise ValueError("Rain-weighted sampling requires dataset.hr_max_rain")

    hr_max_rain = dataset.hr_max_rain.cpu().numpy().astype(np.float64, copy=False)
    bin_indices = np.digitize(
        hr_max_rain, bins=np.asarray(thresholds, dtype=np.float64), right=False
    )
    counts = np.bincount(bin_indices, minlength=len(target_probs))
    if counts.shape[0] != len(target_probs):
        raise ValueError(f"Expected {len(target_probs)} bins, got {counts.shape[0]}")

    weights = np.zeros_like(hr_max_rain, dtype=np.float64)
    for bin_idx, target_prob in enumerate(target_probs):
        count = int(counts[bin_idx])
        if count == 0:
            continue
        weights[bin_indices == bin_idx] = target_prob / count

    return WeightedRandomSampler(
        weights=torch.as_tensor(weights, dtype=torch.double),
        num_samples=num_samples or len(dataset),
        replacement=True,
    )
