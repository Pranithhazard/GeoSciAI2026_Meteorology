from __future__ import annotations

from pathlib import Path

import torch
from torch.utils.data import RandomSampler, WeightedRandomSampler

from geosciai2026.config import load_config
from geosciai2026.data import (
    DEFAULT_TRAIN_YEARS,
    GeoSciTensorDataset,
    build_split_manifests,
    build_split_tensors,
    compute_normalization_stats,
    load_geosciai_data,
)
from geosciai2026.experiment import make_train_loader


def test_real_data_pipeline_shapes_and_targets() -> None:
    loaded = load_geosciai_data(Path("data"), include_hidden_eval=True)
    manifests = build_split_manifests(loaded)
    stats = compute_normalization_stats(loaded, train_years=DEFAULT_TRAIN_YEARS)

    assert len(manifests["train"]) == 5844
    assert len(manifests["val"]) == 1460
    assert len(manifests["val_jja"]) == 368
    assert len(manifests["hidden_eval"]) == 368

    train_dataset = GeoSciTensorDataset(
        build_split_tensors(
            loaded,
            stats,
            manifests["train"],
            include_targets=True,
            wet_threshold=0.1,
        )
    )
    hidden_dataset = GeoSciTensorDataset(
        build_split_tensors(
            loaded,
            stats,
            manifests["hidden_eval"],
            include_targets=False,
            hidden_eval=True,
            wet_threshold=0.1,
        )
    )

    sample = train_dataset[0]
    assert sample["x_lr"].shape == (8, 10, 10)
    assert sample["z_hr"].shape == (1, 50, 50)
    assert sample["y_hr"].shape == (1, 50, 50)
    assert sample["wet_target"].shape == (1, 50, 50)
    assert sample["amount_target_log"].shape == (1, 50, 50)
    assert sample["x_lr"].dtype == torch.float32
    assert sample["z_hr"].dtype == torch.float32
    assert sample["y_hr"].dtype == torch.float32
    assert sample["wet_target"].dtype == torch.float32
    assert sample["amount_target_log"].dtype == torch.float32
    assert torch.all((sample["wet_target"] == 0) | (sample["wet_target"] == 1))
    assert torch.all(sample["amount_target_log"] >= 0)

    hidden_sample = hidden_dataset[0]
    assert hidden_sample["x_lr"].shape == (8, 10, 10)
    assert hidden_sample["z_hr"].shape == (1, 50, 50)
    assert "y_hr" not in hidden_sample
    assert "wet_target" not in hidden_sample


def test_v2_train_loader_uses_plain_shuffle_without_weighted_sampler() -> None:
    config = load_config("configs/wgangp_v2_occurrence_amount.yaml")
    loaded = load_geosciai_data(Path("data"), include_hidden_eval=False)
    manifests = build_split_manifests(loaded)
    stats = compute_normalization_stats(loaded, train_years=DEFAULT_TRAIN_YEARS)
    dataset = GeoSciTensorDataset(
        build_split_tensors(
            loaded,
            stats,
            manifests["train"],
            include_targets=True,
            wet_threshold=0.1,
        )
    )
    loader = make_train_loader(config, dataset, phase="content")
    assert not isinstance(loader.sampler, WeightedRandomSampler)
    assert isinstance(loader.sampler, RandomSampler)
