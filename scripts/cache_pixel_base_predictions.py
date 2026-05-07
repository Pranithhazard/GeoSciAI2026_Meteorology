#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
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
    compute_lograin_stats,
    compute_residual_stats_from_cache,
    normalize_lograin,
    prepare_pixel_diffusion_datasets,
)
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models import PixelBaseUNet
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cache pixel-base predictions for residual diffusion."
    )
    parser.add_argument("--config", type=str, default="configs/pixel_base_lograin_v1.yaml")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="saved_models/pixel_base_lograin_v1/best_jja_rmse.pt",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    return parser.parse_args()


def _lr_channels(config: dict[str, object]) -> int:
    if bool(config["model"].get("use_lr_rain", True)):
        return len(LR_CHANNEL_ORDER)
    return len(LR_CHANNEL_ORDER_NO_RAIN)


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


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


@torch.no_grad()
def _cache_split(
    *,
    model: PixelBaseUNet,
    dataset,
    device: torch.device,
    rain_stats: RainTransformStats,
    batch_size: int,
    num_workers: int,
    pin_memory: bool,
    path: Path,
) -> dict[str, object]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    model.eval()
    base_s: list[np.ndarray] = []
    target_s: list[np.ndarray] = []
    y_hr: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []
    for batch in loader:
        batch = _move_batch(batch, device)
        pred = model(batch["x_lr"], batch["z_hr"])["base_s"]
        target = normalize_lograin(batch["y_hr"], rain_stats)
        base_s.append(pred.detach().cpu().numpy().astype(np.float32, copy=False))
        target_s.append(target.detach().cpu().numpy().astype(np.float32, copy=False))
        y_hr.append(batch["y_hr"].detach().cpu().numpy().astype(np.float32, copy=False))
        years.append(batch["year"].detach().cpu().numpy().astype(np.int64, copy=False))
        timesteps.append(batch["timestep"].detach().cpu().numpy().astype(np.int64, copy=False))

    payload = {
        "base_s": np.concatenate(base_s, axis=0),
        "target_s": np.concatenate(target_s, axis=0),
        "y_hr": np.concatenate(y_hr, axis=0),
        "year": np.concatenate(years, axis=0),
        "timestep": np.concatenate(timesteps, axis=0),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return {
        "path": str(path),
        "count": int(payload["base_s"].shape[0]),
        "base_s_shape": list(payload["base_s"].shape),
        "target_s_shape": list(payload["target_s"].shape),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:1"))
    _, _, _, datasets = prepare_pixel_diffusion_datasets(config, root=ROOT)

    model = _build_model(config).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=model, map_location=device)
    rain_stats = _load_rain_stats(checkpoint, datasets["train"])

    run_dirs = resolve_run_dirs(config, root=ROOT)
    output_dir = Path(args.output_dir) if args.output_dir else run_dirs["run"] / "base_cache"
    output_dir.mkdir(parents=True, exist_ok=True)

    validation_cfg = config.get("validation", {})
    training_cfg = config.get("training", {})
    batch_size = int(validation_cfg.get("batch_size", training_cfg.get("batch_size", 16)))
    dataloader_cfg = config.get("dataloader", {})
    num_workers = int(dataloader_cfg.get("num_workers", 0))
    pin_memory = bool(dataloader_cfg.get("pin_memory", True))

    split_summaries = {}
    for split_name in ("train", "val", "val_jja"):
        split_summaries[split_name] = _cache_split(
            model=model,
            dataset=datasets[split_name],
            device=device,
            rain_stats=rain_stats,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=pin_memory,
            path=output_dir / f"{split_name}.npz",
        )

    residual_payload = compute_residual_stats_from_cache(output_dir / "train.npz")
    merged_stats = RainTransformStats(
        lograin_mean=rain_stats.lograin_mean,
        lograin_std=rain_stats.lograin_std,
        residual_mean=float(residual_payload["residual_mean"]),
        residual_std=float(residual_payload["residual_std"]),
    )
    save_json(output_dir / "rain_transform_stats.json", merged_stats.to_dict())
    save_json(output_dir / "residual_stats.json", residual_payload)
    summary = {
        "checkpoint": str(args.checkpoint),
        "output_dir": str(output_dir),
        "rain_transform_stats": merged_stats.to_dict(),
        "splits": split_summaries,
    }
    save_json(output_dir / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
