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
from geosciai2026.eval.latent_diffusion import evaluate_latent_diffusion
from geosciai2026.models import ConditionalLatentDiffusionModel
from geosciai2026.models.latent_prior_net import load_frozen_stage1_backbone
from geosciai2026.training.checkpointing import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a latent diffusion checkpoint.")
    parser.add_argument(
        "--config", type=str, default="configs/stage2b_latent_diffusion_a2_with_lrrain.yaml"
    )
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--guidance-scale", type=float, default=None)
    parser.add_argument("--sampling-steps", type=int, default=None)
    parser.add_argument("--sampling-seed", type=int, default=None)
    return parser.parse_args()


def _build_diffusion_model(
    config: dict[str, object], *, latent_channels: int, latent_hw: tuple[int, int]
):
    model_cfg = config["model"]
    diffusion_cfg = config["diffusion"]
    lr_channels = 8 if bool(model_cfg.get("use_lr_rain", False)) else 7
    return ConditionalLatentDiffusionModel(
        lr_channels=lr_channels,
        prior_use_hr_topography=bool(model_cfg.get("prior_use_hr_topography", False)),
        hr_topography_channels=1,
        temporal_window=int(model_cfg.get("temporal_window", 8)),
        temporal_compression=str(model_cfg.get("temporal_compression", "average")),
        base_channels=int(model_cfg.get("base_channels", 32)),
        recurrent_channels=tuple(int(x) for x in model_cfg.get("recurrent_channels", [32, 64, 64])),
        latent_feature_channels=int(model_cfg.get("latent_feature_channels", 32)),
        cond_channels=int(model_cfg.get("cond_channels", 32)),
        latent_channels=latent_channels,
        latent_hw=latent_hw,
        dropout=float(model_cfg.get("dropout", 0.15)),
        recurrent_dropout=float(model_cfg.get("recurrent_dropout", 0.0)),
        denoiser_base_channels=int(model_cfg.get("denoiser_base_channels", 64)),
        time_embed_dim=int(model_cfg.get("time_embed_dim", 128)),
        diffusion_num_train_timesteps=int(diffusion_cfg.get("num_train_timesteps", 200)),
        diffusion_beta_schedule=str(diffusion_cfg.get("beta_schedule", "linear")),
        diffusion_linear_start=float(diffusion_cfg.get("linear_start", 1.0e-4)),
        diffusion_linear_end=float(diffusion_cfg.get("linear_end", 2.0e-2)),
        p_uncond=float(diffusion_cfg.get("p_uncond", 0.1)),
        guidance_scale=float(diffusion_cfg.get("guidance_scale", 1.0)),
        ddim_eta=float(diffusion_cfg.get("eta", 0.0)),
        latent_scaling_enabled=bool(model_cfg.get("use_latent_scaling", True)),
    )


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
    diffusion_model = _build_diffusion_model(
        config,
        latent_channels=frozen_backbone.latent_channels,
        latent_hw=frozen_backbone.latent_hw,
    ).to(device)
    checkpoint = load_checkpoint(args.checkpoint, generator=diffusion_model, map_location=device)

    latent_scaling = checkpoint.get("latent_scaling")
    if latent_scaling is not None:
        diffusion_model.set_latent_scale_factor(float(latent_scaling.get("scale_factor", 1.0)))

    diffusion_cfg = config["diffusion"]
    sampling_seed = (
        validation_cfg.get("sample_seed")
        if args.sampling_seed is None
        else args.sampling_seed
    )
    metrics = evaluate_latent_diffusion(
        diffusion_model,
        frozen_backbone,
        val_loader,
        device=device,
        amp_enabled=bool(config.get("amp", False)),
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
        prior_use_hr_topography=bool(config["model"].get("prior_use_hr_topography", False)),
        guidance_scale=float(
            diffusion_cfg.get("guidance_scale", 1.0)
            if args.guidance_scale is None
            else args.guidance_scale
        ),
        sampling_steps=int(
            diffusion_cfg.get("sampling_steps", 25)
            if args.sampling_steps is None
            else args.sampling_steps
        ),
        sampling_seed=None if sampling_seed is None else int(sampling_seed),
        jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
    )
    payload = {
        "checkpoint": args.checkpoint,
        "epoch": checkpoint.get("epoch"),
        "stage1_backbone_run": stage1_config.get("run_name"),
        "stage1_backbone_checkpoint_epoch": stage1_checkpoint.get("epoch"),
        "latent_scaling": latent_scaling,
        "saved_metrics": checkpoint.get("metrics", {}),
        "evaluated_metrics": {
            "full": metrics["full"],
            "jja": metrics["jja"],
            "posterior": metrics["posterior"],
        },
    }
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
