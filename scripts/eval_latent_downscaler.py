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

from cache_rain_latents import build_frozen_backbone

from geosciai2026.config import load_config, resolve_device, set_seed
from geosciai2026.data.latent_downscaling import (
    LatentTargetStats,
    load_latent_downscaling_datasets,
)
from geosciai2026.eval.latent_downscaling import (
    evaluate_latent_downscaler,
    flatten_latent_downscaling_metrics,
)
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.latent_downscaler import build_latent_downscaler
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate LR-to-A5 latent downscaler.")
    parser.add_argument("--config", type=str, default="configs/ld0_a5_resnet_current_lrrain.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-arrays", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:0"))
    run_dirs = resolve_run_dirs(config, root=ROOT)
    _, datasets, metadata = load_latent_downscaling_datasets(config, root=ROOT)
    config["model"]["input_channels"] = int(metadata["input_channels"])
    latent_stats = LatentTargetStats.from_dict(metadata["latent_target_stats"])

    model = build_latent_downscaler(config).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=model, map_location=device)
    frozen_backbone = build_frozen_backbone(config, device=device)
    val_loader = DataLoader(
        datasets["val"],
        batch_size=int(config.get("validation", {}).get("batch_size", 128)),
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )
    metrics = evaluate_latent_downscaler(
        model,
        val_loader,
        frozen_backbone=frozen_backbone,
        latent_stats=latent_stats,
        device=device,
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
        jja_slice=slice(int(config["split"]["jja_start"]), int(config["split"]["jja_stop"])),
        event_threshold=float(metadata["event_threshold"]),
        tail_abs_threshold=float(metadata["tail_abs_threshold"]),
    )
    flat = flatten_latent_downscaling_metrics(metrics)
    output = {
        "checkpoint": args.checkpoint,
        "epoch": int(checkpoint.get("epoch", -1)),
        "metrics": flat,
    }
    save_json(run_dirs["run"] / "eval_summary.json", output)
    if args.save_arrays:
        arrays = metrics["arrays"]
        np.savez_compressed(
            run_dirs["run"] / "eval_predictions.npz",
            pred_latent=arrays["pred_latent"],
            true_latent=arrays["true_latent"],
            pred_latent_norm=arrays["pred_latent_norm"],
            true_latent_norm=arrays["true_latent_norm"],
            pred_rain=arrays["pred_rain"],
            true_mu_rain=arrays["true_mu_rain"],
            true_rain=arrays["true_rain"],
            year=arrays["year"],
            timestep=arrays["timestep"],
        )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
