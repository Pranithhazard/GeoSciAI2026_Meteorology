#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device
from geosciai2026.data.latent_prior import prepare_latent_prior_datasets
from geosciai2026.eval.latent_prior import evaluate_latent_prior
from geosciai2026.models import DeterministicLatentRegressor, GaussianLatentPriorNet
from geosciai2026.models.latent_prior_net import load_frozen_stage1_backbone
from geosciai2026.training.checkpointing import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a frozen-backbone latent-prior checkpoint."
    )
    parser.add_argument("--config", type=str, default="configs/stage2_latent_regressor_a2.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _build_prior_model(config, *, latent_channels: int, latent_hw: tuple[int, int]):
    model_cfg = config["model"]
    lr_channels = 8 if bool(model_cfg.get("use_lr_rain", False)) else 7
    common_kwargs = dict(
        lr_channels=lr_channels,
        prior_use_hr_topography=bool(model_cfg.get("prior_use_hr_topography", False)),
        hr_topography_channels=1,
        temporal_window=int(model_cfg.get("temporal_window", 8)),
        temporal_compression=str(model_cfg.get("temporal_compression", "average")),
        base_channels=int(model_cfg.get("base_channels", 32)),
        recurrent_channels=tuple(int(x) for x in model_cfg.get("recurrent_channels", [32, 64, 64])),
        latent_channels=latent_channels,
        latent_hw=latent_hw,
        latent_feature_channels=int(model_cfg.get("latent_feature_channels", 32)),
        dropout=float(model_cfg.get("dropout", 0.15)),
        recurrent_dropout=float(model_cfg.get("recurrent_dropout", 0.0)),
    )
    prior_variant = str(model_cfg.get("prior_variant", "deterministic"))
    if prior_variant == "deterministic":
        return DeterministicLatentRegressor(**common_kwargs), prior_variant
    if prior_variant == "gaussian":
        return GaussianLatentPriorNet(**common_kwargs), prior_variant
    raise ValueError(f"Unsupported prior_variant: {prior_variant}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    device = resolve_device(config.get("device", "cuda:1"))

    _, _, _, datasets = prepare_latent_prior_datasets(config, root=ROOT)
    validation_cfg = config.get("validation", {})
    training_cfg = config["training"]
    val_loader = DataLoader(
        datasets["val"],
        batch_size=int(validation_cfg.get("batch_size", training_cfg.get("batch_size", 16))),
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )

    frozen_backbone, stage1_config, stage1_checkpoint = load_frozen_stage1_backbone(
        config,
        root=ROOT,
        device=device,
    )
    prior_model, prior_variant = _build_prior_model(
        config,
        latent_channels=frozen_backbone.latent_channels,
        latent_hw=frozen_backbone.latent_hw,
    )
    prior_model = prior_model.to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=prior_model, map_location=device)
    metrics = evaluate_latent_prior(
        prior_model,
        frozen_backbone,
        val_loader,
        device=device,
        amp_enabled=bool(config.get("amp", False)),
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
        prior_variant=prior_variant,
        prior_use_hr_topography=bool(config["model"].get("prior_use_hr_topography", False)),
        jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
    )
    payload = {
        "checkpoint": args.checkpoint,
        "epoch": checkpoint.get("epoch"),
        "stage1_backbone_run": stage1_config.get("run_name"),
        "stage1_backbone_checkpoint_epoch": stage1_checkpoint.get("epoch"),
        "saved_metrics": checkpoint.get("metrics", {}),
        "evaluated_metrics": {
            "full": metrics["full"],
            "jja": metrics["jja"],
        },
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
