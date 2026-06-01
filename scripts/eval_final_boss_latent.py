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

from geosciai2026.config import load_config, resolve_device
from geosciai2026.data.final_boss import (
    LatentStats,
    RainTransformStats,
    load_final_boss_latent_datasets,
)
from geosciai2026.eval.final_boss import evaluate_final_boss_latent_model
from geosciai2026.models.final_boss_autoencoder import build_final_boss_autoencoder
from geosciai2026.models.final_boss_latent import build_final_boss_latent_model
from geosciai2026.training.checkpointing import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate final-boss latent model.")
    parser.add_argument("--config", type=str, default="configs/fb_ddpm_z8.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-arrays", type=str, default=None)
    return parser.parse_args()


def _load_deterministic_source(config, metadata, device):
    checkpoint_path = config["model"].get("deterministic_checkpoint")
    if not checkpoint_path:
        return None
    det_config_path = config["model"].get(
        "deterministic_config",
        "configs/fb_det_resnet_z8.yaml",
    )
    det_config = load_config(det_config_path)
    det_config["model"]["input_channels"] = int(metadata["input_channels"])
    model = build_final_boss_latent_model(det_config).to(device)
    load_checkpoint(checkpoint_path, generator=model, map_location=device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    device = resolve_device(str(config.get("device", "cuda:0")))
    _, datasets, metadata = load_final_boss_latent_datasets(config, root=ROOT)
    config["model"]["input_channels"] = int(metadata["input_channels"])
    model = build_final_boss_latent_model(config).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=model, map_location=device)

    ae_cfg = load_config(config["model"]["autoencoder_config"])
    autoencoder = build_final_boss_autoencoder(ae_cfg).to(device)
    ae_checkpoint = load_checkpoint(
        config["model"]["autoencoder_checkpoint"],
        generator=autoencoder,
        map_location=device,
    )
    rain_stats = RainTransformStats.from_dict(ae_checkpoint["rain_transform_stats"])
    latent_stats = LatentStats.from_dict(metadata["latent_stats"])
    loader = DataLoader(
        datasets.get("val_jja", datasets["val"]),
        batch_size=int(config.get("validation", {}).get("batch_size", 128)),
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )
    variant = str(config["model"].get("variant", "deterministic")).lower()
    source_model = _load_deterministic_source(config, metadata, device)
    metrics = evaluate_final_boss_latent_model(
        model,
        loader,
        autoencoder=autoencoder,
        latent_stats=latent_stats,
        rain_stats=rain_stats,
        device=device,
        variant=variant,
        source_mode=str(config["model"].get("source_mode", "lr_anchor")),
        num_samples=int(config.get("validation", {}).get("num_samples", 16)),
        sampling_steps=int(config.get("validation", {}).get("sampling_steps", 50)),
        sampler=str(config.get("validation", {}).get("sampler", "ddim")),
        si_integrator=str(config.get("validation", {}).get("si_integrator", "em")),
        si_sigma_sample=config.get("validation", {}).get("si_sigma_sample"),
        deterministic_source_model=source_model,
    )
    if args.save_arrays:
        arrays = metrics["arrays"]
        path = Path(args.save_arrays)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
    print(
        json.dumps(
            {
                "checkpoint": args.checkpoint,
                "epoch": checkpoint.get("epoch"),
                "sample_rain": metrics["sample_rain"],
                "ensemble_rain": metrics["ensemble_rain"],
                "best_rain": metrics["best_rain"],
                "sample_latent": metrics["sample_latent"],
                "ensemble_latent": metrics["ensemble_latent"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
