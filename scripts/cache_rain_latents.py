#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device, set_seed
from geosciai2026.data.hr_rain_autoencoder import prepare_hr_rain_autoencoder_datasets
from geosciai2026.data.rain_latent_dynamics import (
    RainLatentCache,
    cache_path_for_split,
    save_rain_latent_cache,
    valid_window_target_indices,
)
from geosciai2026.experiment import resolve_repo_relative_path
from geosciai2026.models.hr_rain_beta_vae import HRRainBetaVAE
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache frozen A5-O posterior means for dynamics.")
    parser.add_argument("--config", type=str, default="configs/rain_latent_dyn_convgru_a5.yaml")
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def build_frozen_backbone(config: dict[str, Any], *, device: torch.device) -> HRRainBetaVAE:
    model_cfg = config["model"]
    stage1_config_path = resolve_repo_relative_path(ROOT, model_cfg["stage1_backbone_config"])
    stage1_checkpoint_path = resolve_repo_relative_path(
        ROOT,
        model_cfg["stage1_backbone_checkpoint"],
    )
    stage1_cfg = load_config(stage1_config_path)
    stage1_model_cfg = stage1_cfg["model"]
    stage1_training_cfg = stage1_cfg["training"]
    kl_cfg = stage1_training_cfg.get("kl", {})
    model = HRRainBetaVAE(
        base_channels=int(stage1_model_cfg.get("base_channels", 32)),
        latent_channels=int(stage1_model_cfg.get("latent_channels", 1)),
        latent_hw=tuple(int(v) for v in stage1_model_cfg.get("latent_hw", [10, 10])),
        dropout=float(stage1_model_cfg.get("dropout", 0.1)),
        decoder_use_hr_topography=bool(stage1_model_cfg.get("decoder_use_hr_topography", True)),
        amount_log_max=float(stage1_model_cfg.get("amount_log_max", 6.0)),
        use_kl=bool(kl_cfg.get("use_kl", True)),
        use_observable_head=bool(stage1_model_cfg.get("observable_head", False)),
        observable_dim=int(stage1_model_cfg.get("observable_dim", 7)),
        observable_hidden_dim=int(stage1_model_cfg.get("observable_hidden_dim", 128)),
    ).to(device)
    load_checkpoint(stage1_checkpoint_path, generator=model, map_location=device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def encode_split(
    model: HRRainBetaVAE,
    dataset,
    *,
    device: torch.device,
    batch_size: int,
) -> RainLatentCache:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )
    mu_parts: list[np.ndarray] = []
    logvar_parts: list[np.ndarray] = []
    z_hr_parts: list[np.ndarray] = []
    y_hr_parts: list[np.ndarray] = []
    year_parts: list[np.ndarray] = []
    timestep_parts: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x_hr_rain"].to(device)
            mu, logvar = model.encode(x)
            mu_parts.append(mu.detach().cpu().numpy())
            logvar_parts.append(logvar.detach().cpu().numpy())
            z_hr_parts.append(batch["z_hr"].numpy())
            y_hr_parts.append(batch["x_hr_rain"].numpy())
            year_parts.append(batch["year"].numpy())
            timestep_parts.append(batch["timestep"].numpy())
    return RainLatentCache(
        mu=np.concatenate(mu_parts, axis=0),
        logvar=np.concatenate(logvar_parts, axis=0),
        z_hr=np.concatenate(z_hr_parts, axis=0),
        y_hr=np.concatenate(y_hr_parts, axis=0),
        year=np.concatenate(year_parts, axis=0),
        timestep=np.concatenate(timestep_parts, axis=0),
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:0"))
    history_length = int(config["model"].get("history_length", 8))
    batch_size = int(config.get("validation", {}).get("batch_size", 128))

    stage1_cfg = load_config(
        resolve_repo_relative_path(ROOT, config["model"]["stage1_backbone_config"])
    )
    _, manifests, stats, datasets = prepare_hr_rain_autoencoder_datasets(stage1_cfg, root=ROOT)
    model = build_frozen_backbone(config, device=device)

    summary: dict[str, Any] = {
        "device": str(device),
        "history_length": history_length,
        "stage1_backbone_config": config["model"]["stage1_backbone_config"],
        "stage1_backbone_checkpoint": config["model"]["stage1_backbone_checkpoint"],
        "splits": {},
    }
    for split in ("train", "val", "val_jja"):
        cache = encode_split(model, datasets[split], device=device, batch_size=batch_size)
        path = cache_path_for_split(config, split, root=ROOT)
        save_rain_latent_cache(path, cache)
        windows = valid_window_target_indices(cache, history_length)
        summary["splits"][split] = {
            "path": str(path),
            "count": int(cache.mu.shape[0]),
            "window_count": int(windows.shape[0]),
            "latent_shape": list(cache.latent_shape),
            "year_count": len({int(ref.year) for ref in manifests[split]}),
        }

    cache_dir = cache_path_for_split(config, "train", root=ROOT).parent
    save_json(cache_dir / "summary.json", summary)
    save_json(cache_dir / "normalization_stats.json", stats.to_dict())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
