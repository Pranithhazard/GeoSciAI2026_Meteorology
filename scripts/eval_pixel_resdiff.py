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
    PixelResidualDataset,
    RainTransformStats,
    prepare_pixel_diffusion_datasets,
)
from geosciai2026.eval.pixel_diffusion import evaluate_pixel_resdiff
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models import PixelResidualDiffusionModel
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate pixel residual diffusion.")
    parser.add_argument("--config", type=str, default="configs/pixel_resdiff_v1.yaml")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="saved_models/pixel_resdiff_v1/best_jja_rmse.pt",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--sampler", choices=["ddim", "ddpm"], default=None)
    parser.add_argument("--sampling-steps", type=int, default=None)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--sampling-seed", type=int, default=None)
    parser.add_argument("--sample-residual-clip", type=float, default=None)
    parser.add_argument("--residual-scale", type=float, default=1.0)
    parser.add_argument("--save-arrays", action="store_true")
    return parser.parse_args()


def _lr_channels(config: dict[str, object]) -> int:
    if bool(config["model"].get("use_lr_rain", True)):
        return len(LR_CHANNEL_ORDER)
    return len(LR_CHANNEL_ORDER_NO_RAIN)


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _load_rain_stats(checkpoint: dict[str, object], cache_dir: Path) -> RainTransformStats:
    payload = checkpoint.get("rain_transform_stats")
    if isinstance(payload, dict):
        return RainTransformStats.from_dict(payload)
    stats_path = cache_dir / "rain_transform_stats.json"
    with stats_path.open("r", encoding="utf-8") as handle:
        return RainTransformStats.from_dict(json.load(handle))


def _build_model(config: dict[str, object]) -> PixelResidualDiffusionModel:
    model_cfg = config["model"]
    diffusion_cfg = config["diffusion"]
    return PixelResidualDiffusionModel(
        lr_channels=_lr_channels(config),
        temporal_window=int(model_cfg.get("temporal_window", 8)),
        base_channels=int(model_cfg.get("base_channels", 48)),
        time_embed_dim=int(model_cfg.get("time_embed_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.05)),
        diffusion_num_train_timesteps=int(diffusion_cfg.get("num_train_timesteps", 1000)),
        diffusion_beta_schedule=str(diffusion_cfg.get("beta_schedule", "cosine")),
        diffusion_linear_start=float(diffusion_cfg.get("linear_start", 1.0e-4)),
        diffusion_linear_end=float(diffusion_cfg.get("linear_end", 2.0e-2)),
        ddim_eta=float(diffusion_cfg.get("eta", 0.0)),
        sample_residual_clip=model_cfg.get("sample_residual_clip", 20.0),
    )


def _strip_arrays(metrics: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in metrics.items() if key != "arrays"}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:1"))

    _, _, _, datasets = prepare_pixel_diffusion_datasets(config, root=ROOT)
    cache_dir = _resolve_path(config["base"]["cache_dir"])
    val_dataset = PixelResidualDataset(datasets["val"], cache_dir / "val.npz")

    if args.sample_residual_clip is not None:
        config["model"]["sample_residual_clip"] = float(args.sample_residual_clip)
    model = _build_model(config).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=model, map_location=device)
    rain_stats = _load_rain_stats(checkpoint, cache_dir)

    validation_cfg = config.get("validation", {})
    dataloader_cfg = config.get("dataloader", {})
    loader = DataLoader(
        val_dataset,
        batch_size=int(validation_cfg.get("batch_size", config["training"].get("batch_size", 16))),
        shuffle=False,
        num_workers=int(dataloader_cfg.get("num_workers", 0)),
        pin_memory=bool(dataloader_cfg.get("pin_memory", True)),
    )
    sampler = args.sampler or str(
        validation_cfg.get("sampler", config["diffusion"].get("sampler", "ddim"))
    )
    sampling_steps = int(
        args.sampling_steps
        if args.sampling_steps is not None
        else validation_cfg.get("sampling_steps", config["diffusion"].get("sampling_steps", 50))
    )
    num_samples = int(
        args.num_samples
        if args.num_samples is not None
        else validation_cfg.get("num_samples", config["diffusion"].get("num_eval_samples", 4))
    )
    sampling_seed = (
        args.sampling_seed
        if args.sampling_seed is not None
        else validation_cfg.get("sample_seed", 123)
    )
    sampling_seed = None if sampling_seed is None else int(sampling_seed)

    metrics = evaluate_pixel_resdiff(
        model,
        loader,
        device=device,
        stats=rain_stats,
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
        sampler=sampler,
        sampling_steps=sampling_steps,
        num_samples=num_samples,
        sampling_seed=sampling_seed,
        residual_scale=float(args.residual_scale),
        jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
    )
    result = {
        "checkpoint": str(args.checkpoint),
        "epoch": int(checkpoint.get("epoch", -1)),
        "sampler": sampler,
        "sampling_steps": sampling_steps,
        "num_samples": num_samples,
        "sampling_seed": sampling_seed,
        "sample_residual_clip": config["model"].get("sample_residual_clip"),
        "residual_scale": float(args.residual_scale),
        "metrics": _strip_arrays(metrics),
    }
    run_dirs = resolve_run_dirs(config, root=ROOT)
    eval_dir = run_dirs["run"] / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.checkpoint).stem
    suffix = f"{sampler}_steps{sampling_steps}_n{num_samples}_seed{sampling_seed}"
    save_json(eval_dir / f"{stem}_{suffix}.json", result)
    if args.save_arrays:
        arrays = metrics["arrays"]
        np.savez_compressed(
            eval_dir / f"{stem}_{suffix}.npz",
            sample_prediction=arrays["sample_prediction"].astype(np.float32, copy=False),
            ensemble_prediction=arrays["ensemble_prediction"].astype(np.float32, copy=False),
            base_prediction=arrays["base_prediction"].astype(np.float32, copy=False),
            target=arrays["target"].astype(np.float32, copy=False),
            residual_sample=arrays["residual_sample"].astype(np.float32, copy=False),
            year=arrays["year"],
            timestep=arrays["timestep"],
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
