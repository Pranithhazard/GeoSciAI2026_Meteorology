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
from geosciai2026.data.lr_meteorology_autoencoder import (
    DEFAULT_LR_MET_DYNAMIC_VARS,
    prepare_lr_meteorology_autoencoder_datasets,
    validate_lr_met_dynamic_vars,
)
from geosciai2026.eval.lr_meteorology_autoencoder import evaluate_lr_meteorology_autoencoder
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.lr_meteorology_beta_vae import LRMeteorologyBetaVAE
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an LR-meteorology beta-VAE.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--save-arrays", action="store_true")
    return parser.parse_args()


def _dynamic_vars(config: dict[str, object]) -> tuple[str, ...]:
    return validate_lr_met_dynamic_vars(
        config.get("data", {}).get("dynamic_vars", DEFAULT_LR_MET_DYNAMIC_VARS)
    )


def _build_model(config: dict[str, object], *, in_channels: int) -> LRMeteorologyBetaVAE:
    model_cfg = config["model"]
    training_cfg = config["training"]
    kl_cfg = training_cfg.get("kl", {})
    latent_hw = tuple(int(v) for v in model_cfg.get("latent_hw", [10, 10]))
    return LRMeteorologyBetaVAE(
        in_channels=in_channels,
        out_channels=in_channels,
        lr_topography_channels=1,
        base_channels=int(model_cfg.get("base_channels", 32)),
        latent_channels=int(model_cfg.get("latent_channels", 1)),
        latent_hw=latent_hw,
        dropout=float(model_cfg.get("dropout", 0.1)),
        decoder_use_lr_topography=bool(model_cfg.get("decoder_use_lr_topography", True)),
        use_kl=bool(kl_cfg.get("use_kl", True)),
    )


def _without_arrays(payload: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in payload.items() if key != "arrays"}


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    device = resolve_device(config.get("device", "cuda:0"))
    amp_enabled = bool(config.get("amp", False))
    dynamic_vars = _dynamic_vars(config)
    run_dirs = resolve_run_dirs(config, root=ROOT)

    _, _, _, datasets = prepare_lr_meteorology_autoencoder_datasets(config, root=ROOT)
    val_dataset = datasets["val"]
    val_batch_size = int(config.get("validation", {}).get("batch_size", 32))
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )

    model = _build_model(config, in_channels=len(dynamic_vars)).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=model, map_location=device)
    metrics = evaluate_lr_meteorology_autoencoder(
        model,
        val_loader,
        device=device,
        amp_enabled=amp_enabled,
        jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
        dynamic_vars=dynamic_vars,
        save_arrays=args.save_arrays,
    )

    result = {
        "checkpoint": args.checkpoint,
        "epoch": int(checkpoint.get("epoch", -1)),
        "dynamic_vars": list(dynamic_vars),
        "metrics": _without_arrays(metrics),
    }
    out_path = run_dirs["run"] / "eval_lr_meteorology_vae.json"
    save_json(out_path, result)
    if args.save_arrays:
        arrays = metrics["arrays"]
        np.savez_compressed(
            run_dirs["run"] / "eval_lr_meteorology_vae_arrays.npz",
            prediction=arrays["prediction"].astype(np.float32, copy=False),
            target=arrays["target"].astype(np.float32, copy=False),
            mu=arrays["mu"].astype(np.float32, copy=False),
            logvar=arrays["logvar"].astype(np.float32, copy=False),
            year=arrays["year"],
            timestep=arrays["timestep"],
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
