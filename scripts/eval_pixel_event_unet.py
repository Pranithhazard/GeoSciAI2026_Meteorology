#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device, set_seed
from geosciai2026.data import (
    LR_CHANNEL_ORDER,
    LR_CHANNEL_ORDER_NO_RAIN,
    RainTransformStats,
    build_rain_event_datasets,
    compute_lograin_stats,
    prepare_pixel_diffusion_datasets,
)
from geosciai2026.eval.pixel_diffusion import evaluate_pixel_base
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models import PixelBaseUNet
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate event-only direct pixel U-Net.")
    parser.add_argument("--config", type=str, default="configs/pixel_event_unet_v1.yaml")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="saved_models/pixel_event_unet_v1/best_jja_event_rmse.pt",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-arrays", action="store_true")
    return parser.parse_args()


def _lr_channels(config: dict[str, object]) -> int:
    channel_order = (
        LR_CHANNEL_ORDER
        if bool(config["model"].get("use_lr_rain", True))
        else LR_CHANNEL_ORDER_NO_RAIN
    )
    return len(channel_order)


def _build_model(config: dict[str, object]) -> PixelBaseUNet:
    model_cfg = config["model"]
    return PixelBaseUNet(
        lr_channels=_lr_channels(config),
        temporal_window=int(model_cfg.get("temporal_window", 8)),
        base_channels=int(model_cfg.get("base_channels", 48)),
        dropout=float(model_cfg.get("dropout", 0.05)),
    )


def _load_rain_stats(checkpoint: dict[str, object], train_dataset) -> RainTransformStats:
    payload = checkpoint.get("rain_transform_stats")
    if isinstance(payload, dict):
        return RainTransformStats.from_dict(payload)
    return compute_lograin_stats(train_dataset)


def _make_loader(dataset, config: dict[str, object], *, batch_size: int):
    dataloader_cfg = config.get("dataloader", {})
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=int(dataloader_cfg.get("num_workers", 0)),
        pin_memory=bool(dataloader_cfg.get("pin_memory", True)),
    )


def _strip_arrays(metrics: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in metrics.items() if key != "arrays"}


def _save_arrays(metrics: dict[str, object], path: Path) -> None:
    arrays = metrics["arrays"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        prediction=arrays["prediction"].astype(np.float32, copy=False),
        target=arrays["target"].astype(np.float32, copy=False),
        year=arrays["year"],
        timestep=arrays["timestep"],
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:1"))

    _, _, _, datasets = prepare_pixel_diffusion_datasets(config, root=ROOT)
    event_cfg = config.get("event_filter", {})
    event_threshold, event_datasets = build_rain_event_datasets(
        datasets,
        top_fraction=float(event_cfg.get("top_fraction", 0.25)),
    )

    model = _build_model(config).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=model, map_location=device)
    rain_stats = _load_rain_stats(checkpoint, datasets["train"])

    validation_cfg = config.get("validation", {})
    batch_size = int(validation_cfg.get("batch_size", config["training"].get("batch_size", 16)))
    loaders = {
        "val": _make_loader(datasets["val"], config, batch_size=batch_size),
        "event_val": _make_loader(event_datasets["val"], config, batch_size=batch_size),
        "val_jja": _make_loader(datasets["val_jja"], config, batch_size=batch_size),
        "event_val_jja": _make_loader(event_datasets["val_jja"], config, batch_size=batch_size),
    }

    jja_slice = slice(config["split"]["jja_start"], config["split"]["jja_stop"])
    wet_threshold = float(config.get("data", {}).get("wet_threshold", 0.1))
    metrics = {
        name: evaluate_pixel_base(
            model,
            loader,
            device=device,
            stats=rain_stats,
            wet_threshold=wet_threshold,
            jja_slice=jja_slice,
        )
        for name, loader in loaders.items()
    }
    result = {
        "checkpoint": str(args.checkpoint),
        "epoch": int(checkpoint.get("epoch", -1)),
        "event_threshold": event_threshold,
        "event_counts": {name: len(ds) for name, ds in event_datasets.items()},
        "metrics": {name: _strip_arrays(value) for name, value in metrics.items()},
    }
    run_dirs = resolve_run_dirs(config, root=ROOT)
    eval_dir = run_dirs["run"] / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.checkpoint).stem
    save_json(eval_dir / f"{stem}.json", result)
    if args.save_arrays:
        for name, metric in metrics.items():
            _save_arrays(metric, eval_dir / f"{stem}_{name}.npz")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
