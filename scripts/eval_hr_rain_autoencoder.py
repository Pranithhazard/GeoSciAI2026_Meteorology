#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device
from geosciai2026.data.hr_rain_autoencoder import prepare_hr_rain_autoencoder_datasets
from geosciai2026.eval.hr_rain_autoencoder import evaluate_hr_rain_autoencoder
from geosciai2026.models.hr_rain_beta_vae import HRRainBetaVAE
from geosciai2026.training.checkpointing import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an HR-rain autoencoder checkpoint.")
    parser.add_argument("--config", type=str, default="configs/ae_hr_rain_det.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _build_model(config: dict[str, object]) -> HRRainBetaVAE:
    model_cfg = config["model"]
    training_cfg = config["training"]
    kl_cfg = training_cfg.get("kl", {})
    return HRRainBetaVAE(
        in_channels=1,
        hr_topography_channels=1,
        base_channels=int(model_cfg.get("base_channels", 32)),
        latent_channels=int(model_cfg.get("latent_channels", 8)),
        latent_hw=tuple(int(v) for v in model_cfg.get("latent_hw", [7, 7])),
        dropout=float(model_cfg.get("dropout", 0.1)),
        decoder_use_hr_topography=bool(model_cfg.get("decoder_use_hr_topography", False)),
        amount_log_max=float(model_cfg.get("amount_log_max", 6.0)),
        use_kl=bool(kl_cfg.get("use_kl", False)),
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    device = resolve_device(config.get("device", "cuda:1"))

    _, _, _, datasets = prepare_hr_rain_autoencoder_datasets(config, root=ROOT)
    from torch.utils.data import DataLoader

    validation_cfg = config.get("validation", {})
    training_cfg = config["training"]
    val_loader = DataLoader(
        datasets["val"],
        batch_size=int(validation_cfg.get("batch_size", training_cfg.get("batch_size", 32))),
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )

    model = _build_model(config).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=model, map_location=device)
    metrics = evaluate_hr_rain_autoencoder(
        model,
        val_loader,
        device=device,
        amp_enabled=bool(config.get("amp", False)),
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
        jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
    )
    payload = {
        "checkpoint": args.checkpoint,
        "epoch": checkpoint.get("epoch"),
        "saved_metrics": checkpoint.get("metrics", {}),
        "evaluated_metrics": {
            "full": metrics["full"],
            "jja": metrics["jja"],
        },
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
