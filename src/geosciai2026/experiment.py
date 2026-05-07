from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import DataLoader

from .config import ensure_dir
from .data import (
    DEFAULT_TRAIN_YEARS,
    DEFAULT_VAL_YEAR,
    JJA_1998_SLICE,
    LR_CHANNEL_ORDER,
    LR_CHANNEL_ORDER_NO_RAIN,
    GeoSciTensorDataset,
    build_rain_weighted_sampler,
    build_split_manifests,
    build_split_tensors,
    compute_normalization_stats,
    load_geosciai_data,
)
from .models import ConditionalCritic, ConditionalGenerator, GeoTRUNET


def resolve_repo_relative_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _model_family(config: dict[str, Any]) -> str:
    model_cfg = config.get("model", {})
    return str(model_cfg.get("family", "wgangp")).lower()


def _lr_channel_order(config: dict[str, Any]) -> tuple[str, ...]:
    if _model_family(config) != "geotrunet":
        return LR_CHANNEL_ORDER
    if bool(config["model"].get("use_lr_rain", True)):
        return LR_CHANNEL_ORDER
    return LR_CHANNEL_ORDER_NO_RAIN


def _temporal_window(config: dict[str, Any]) -> int:
    if _model_family(config) != "geotrunet":
        return 1
    return int(config["model"].get("temporal_window", 1))


def prepare_datasets(
    config: dict[str, Any],
    *,
    root: Path,
    include_hidden_eval: bool = True,
) -> tuple[object, dict[str, list[object]], object, dict[str, GeoSciTensorDataset]]:
    paths_cfg = config["paths"]
    split_cfg = config["split"]
    data_cfg = config.get("data", {})
    wet_threshold = float(data_cfg.get("wet_threshold", 0.1))
    lr_channel_order = _lr_channel_order(config)
    temporal_window = _temporal_window(config)

    data_root = resolve_repo_relative_path(root, paths_cfg["data_root"])
    train_years = tuple(split_cfg.get("train_years", DEFAULT_TRAIN_YEARS))
    val_year = int(split_cfg.get("val_year", DEFAULT_VAL_YEAR))
    jja_slice = slice(
        split_cfg.get("jja_start", JJA_1998_SLICE.start),
        split_cfg.get("jja_stop", JJA_1998_SLICE.stop),
    )

    loaded = load_geosciai_data(data_root, include_hidden_eval=include_hidden_eval)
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
    if manifests["hidden_eval"]:
        datasets["hidden_eval"] = GeoSciTensorDataset(
            build_split_tensors(
                loaded,
                stats,
                manifests["hidden_eval"],
                include_targets=False,
                hidden_eval=True,
                wet_threshold=wet_threshold,
                lr_channel_order=lr_channel_order,
                temporal_window=temporal_window,
            )
        )
    return loaded, manifests, stats, datasets


def build_model_pair(config: dict[str, Any]) -> tuple[object, object | None]:
    model_cfg = config["model"]
    family = _model_family(config)
    if family == "geotrunet":
        lr_channels = len(_lr_channel_order(config))
        generator = GeoTRUNET(
            lr_channels=lr_channels,
            hr_topography_channels=1,
            temporal_window=int(model_cfg.get("temporal_window", 8)),
            temporal_compression=str(model_cfg.get("temporal_compression", "average")),
            base_channels=int(model_cfg.get("base_channels", 32)),
            recurrent_channels=tuple(
                int(x) for x in model_cfg.get("recurrent_channels", [32, 64, 64])
            ),
            dropout=float(model_cfg.get("dropout", 0.15)),
            recurrent_dropout=float(model_cfg.get("recurrent_dropout", 0.0)),
            amount_log_max=float(model_cfg.get("amount_log_max", 6.0)),
        )
        return generator, None

    generator = ConditionalGenerator(**model_cfg["generator"])
    critic = ConditionalCritic(**model_cfg["critic"])
    return generator, critic


def make_train_loader(
    config: dict[str, Any], dataset: GeoSciTensorDataset, *, phase: str
) -> DataLoader:
    dataloader_cfg = config["dataloader"]
    training_cfg = config["training"]
    sampler_cfg = config.get("sampler", {})

    if _model_family(config) == "geotrunet":
        batch_size = int(training_cfg.get("batch_size", 32))
    elif phase == "content":
        batch_size = int(
            training_cfg.get("batch_size_content", training_cfg.get("batch_size_warmstart", 64))
        )
    else:
        batch_size = int(training_cfg.get("batch_size_gan", 32))

    sampler = None
    shuffle = True
    if sampler_cfg.get("enabled", False):
        sampler = build_rain_weighted_sampler(
            dataset,
            thresholds=tuple(float(x) for x in sampler_cfg["thresholds"]),
            target_probs=tuple(float(x) for x in sampler_cfg["target_probs"]),
        )
        shuffle = False
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=int(dataloader_cfg.get("num_workers", 0)),
        pin_memory=bool(dataloader_cfg.get("pin_memory", True)),
    )


def make_eval_loader(config: dict[str, Any], dataset: GeoSciTensorDataset) -> DataLoader:
    dataloader_cfg = config["dataloader"]
    validation_cfg = config.get("validation", {})
    training_cfg = config["training"]
    validation_batch_size = int(
        validation_cfg.get(
            "batch_size",
            training_cfg.get(
                "validation_batch_size",
                training_cfg.get(
                    "batch_size_gan",
                    training_cfg.get("batch_size_content", training_cfg.get("batch_size", 32)),
                ),
            ),
        )
    )
    return DataLoader(
        dataset,
        batch_size=validation_batch_size,
        shuffle=False,
        num_workers=int(dataloader_cfg.get("num_workers", 0)),
        pin_memory=bool(dataloader_cfg.get("pin_memory", True)),
    )


def resolve_run_dirs(config: dict[str, Any], *, root: Path) -> dict[str, Path]:
    run_name = config["run_name"]
    work_root = ensure_dir(resolve_repo_relative_path(root, config["paths"]["work_root"]))
    models_root = ensure_dir(resolve_repo_relative_path(root, config["paths"]["saved_models_root"]))
    return {
        "run": ensure_dir(work_root / "experiments" / run_name),
        "models": ensure_dir(models_root / run_name),
    }
