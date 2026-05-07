from __future__ import annotations

from pathlib import Path
from typing import Any

from .constants import (
    DEFAULT_TRAIN_YEARS,
    DEFAULT_VAL_YEAR,
    JJA_1998_SLICE,
    LR_CHANNEL_ORDER,
    LR_CHANNEL_ORDER_NO_RAIN,
)
from .dataset import GeoSciTensorDataset, build_split_tensors
from .io import LoadedGeoSciData, load_geosciai_data
from .normalization import NormalizationStats, compute_normalization_stats
from .splits import SampleRef, build_split_manifests


def _resolve_repo_relative_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _lr_channel_order(config: dict[str, Any]) -> tuple[str, ...]:
    if bool(config["model"].get("use_lr_rain", False)):
        return LR_CHANNEL_ORDER
    return LR_CHANNEL_ORDER_NO_RAIN


def prepare_latent_prior_datasets(
    config: dict[str, Any],
    *,
    root: Path,
) -> tuple[
    LoadedGeoSciData,
    dict[str, list[SampleRef]],
    NormalizationStats,
    dict[str, GeoSciTensorDataset],
]:
    paths_cfg = config["paths"]
    split_cfg = config["split"]
    data_cfg = config.get("data", {})
    wet_threshold = float(data_cfg.get("wet_threshold", 0.1))
    lr_channel_order = _lr_channel_order(config)
    temporal_window = int(config["model"].get("temporal_window", 8))

    data_root = _resolve_repo_relative_path(root, str(paths_cfg["data_root"]))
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
        temporal_window=temporal_window,
    )
    stats = compute_normalization_stats(loaded, train_years=train_years)

    datasets = {
        "train": GeoSciTensorDataset(
            build_split_tensors(
                loaded,
                stats,
                manifests["train"],
                include_targets=True,
                wet_threshold=wet_threshold,
                lr_channel_order=lr_channel_order,
                temporal_window=temporal_window,
            )
        ),
        "val": GeoSciTensorDataset(
            build_split_tensors(
                loaded,
                stats,
                manifests["val"],
                include_targets=True,
                wet_threshold=wet_threshold,
                lr_channel_order=lr_channel_order,
                temporal_window=temporal_window,
            )
        ),
        "val_jja": GeoSciTensorDataset(
            build_split_tensors(
                loaded,
                stats,
                manifests["val_jja"],
                include_targets=True,
                wet_threshold=wet_threshold,
                lr_channel_order=lr_channel_order,
                temporal_window=temporal_window,
            )
        ),
    }
    return loaded, manifests, stats, datasets
