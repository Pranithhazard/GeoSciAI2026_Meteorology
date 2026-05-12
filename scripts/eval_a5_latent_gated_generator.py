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

from cache_rain_latents import build_frozen_backbone

from geosciai2026.config import load_config, resolve_device, set_seed
from geosciai2026.data.a5_latent_generative import (
    latent_stats_from_metadata,
    load_a5_latent_generative_datasets,
)
from geosciai2026.data.latent_downscaling import denormalize_latent_tensor
from geosciai2026.eval.a5_latent_generative import (
    _select_best,
    combine_gated_samples,
    flatten_a5_latent_generative_metrics,
    sample_a5_latent_generator,
    save_a5_generative_preview,
    summarize_a5_generative_arrays,
)
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.a5_latent_generative import build_a5_latent_generator
from geosciai2026.training.checkpointing import load_checkpoint, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate dry/wet gated LG0/LG1 generator.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/lg_gated_lg0_lg1_current_lrrain.yaml",
    )
    parser.add_argument("--dry-checkpoint", type=str, default=None)
    parser.add_argument("--wet-checkpoint", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--split", type=str, default="train,val,val_jja")
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--sampling-seed", type=int, default=123)
    parser.add_argument("--output-tag", type=str, default=None)
    parser.add_argument("--save-arrays", action="store_true")
    return parser.parse_args()


def _make_loader(config, dataset, *, batch_size: int):
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=int(config.get("dataloader", {}).get("num_workers", 0)),
        pin_memory=bool(config.get("dataloader", {}).get("pin_memory", True)),
    )


def _tagged_name(stem: str, tag: str | None, suffix: str) -> str:
    if not tag:
        return f"{stem}{suffix}"
    safe_tag = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in tag)
    return f"{stem}_{safe_tag}{suffix}"


def _decode_latents(frozen_backbone, latent_norm: torch.Tensor, z_hr: torch.Tensor, stats):
    latent = denormalize_latent_tensor(latent_norm, stats)
    return frozen_backbone.decode(latent, z_hr=z_hr)["rain_recon"]


def _load_generator(
    config: dict,
    checkpoint_path: str,
    *,
    device: torch.device,
    metadata: dict,
):
    config["model"]["input_channels"] = int(metadata["input_channels"])
    model = build_a5_latent_generator(config).to(device)
    checkpoint = load_checkpoint(checkpoint_path, generator=model, map_location=device)
    return model, checkpoint


@torch.no_grad()
def _evaluate_split(
    *,
    dry_model,
    wet_model,
    dry_config: dict,
    wet_config: dict,
    loader: DataLoader,
    frozen_backbone,
    latent_stats,
    device: torch.device,
    num_samples: int,
    sampling_steps: int,
    seed: int,
    dry_lr_rain_mass_threshold: float,
    wet_threshold: float,
    event_threshold: float,
) -> dict:
    dry_model.eval()
    wet_model.eval()
    frozen_backbone.eval()
    dry_variant = str(dry_config["model"].get("variant", "ddpm")).lower()
    wet_variant = str(wet_config["model"].get("variant", "bridge")).lower()
    dry_val_cfg = dry_config.get("validation", {})
    wet_val_cfg = wet_config.get("validation", {})
    sample_latents: list[np.ndarray] = []
    mean_latents: list[np.ndarray] = []
    best_latents: list[np.ndarray] = []
    true_latents: list[np.ndarray] = []
    sample_rains: list[np.ndarray] = []
    mean_rains: list[np.ndarray] = []
    best_rains: list[np.ndarray] = []
    true_mu_rains: list[np.ndarray] = []
    true_rains: list[np.ndarray] = []
    lr_rains: list[np.ndarray] = []
    years: list[np.ndarray] = []
    timesteps: list[np.ndarray] = []
    dry_masks: list[np.ndarray] = []

    for batch_index, batch in enumerate(loader):
        target_norm = batch["target_norm"].to(device)
        z_hr = batch["z_hr"].to(device)
        y_hr = batch["y_hr"].to(device)
        lr_mass = batch["lr_rain"].reshape(batch["lr_rain"].shape[0], -1).sum(dim=1)
        dry_mask = (lr_mass <= float(dry_lr_rain_mass_threshold)).to(device)
        dry_samples = sample_a5_latent_generator(
            dry_model,
            batch,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            variant=dry_variant,
            num_samples=num_samples,
            sampling_steps=sampling_steps,
            sampler=str(dry_val_cfg.get("sampler", "ddim")),
            eta=float(dry_val_cfg.get("eta", 0.0)),
            seed=seed + batch_index * 1009,
            x0_clip=dry_val_cfg.get("x0_clip"),
        )
        wet_samples = sample_a5_latent_generator(
            wet_model,
            batch,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            variant=wet_variant,
            num_samples=num_samples,
            sampling_steps=sampling_steps,
            sampler=str(wet_val_cfg.get("sampler", "bridge")),
            seed=seed + 503 + batch_index * 1009,
            bridge_stochastic=bool(wet_val_cfg.get("bridge_stochastic", True)),
            x0_clip=wet_val_cfg.get("x0_clip"),
        )
        samples = combine_gated_samples(dry_samples, wet_samples, dry_mask)
        sample = samples[0]
        ensemble = samples.mean(dim=0)
        best = _select_best(samples, target_norm)
        sample_rain = _decode_latents(frozen_backbone, sample, z_hr, latent_stats)
        ensemble_rain = _decode_latents(frozen_backbone, ensemble, z_hr, latent_stats)
        best_rain = _decode_latents(frozen_backbone, best, z_hr, latent_stats)
        true_mu_rain = _decode_latents(frozen_backbone, target_norm, z_hr, latent_stats)

        sample_latents.append(sample.cpu().numpy())
        mean_latents.append(ensemble.cpu().numpy())
        best_latents.append(best.cpu().numpy())
        true_latents.append(target_norm.cpu().numpy())
        sample_rains.append(sample_rain.cpu().numpy())
        mean_rains.append(ensemble_rain.cpu().numpy())
        best_rains.append(best_rain.cpu().numpy())
        true_mu_rains.append(true_mu_rain.cpu().numpy())
        true_rains.append(y_hr.cpu().numpy())
        lr_rains.append(batch["lr_rain"].numpy())
        years.append(batch["year"].numpy())
        timesteps.append(batch["timestep"].numpy())
        dry_masks.append(dry_mask.cpu().numpy())

    arrays = {
        "sample_latent_norm": np.concatenate(sample_latents, axis=0),
        "ensemble_latent_norm": np.concatenate(mean_latents, axis=0),
        "best_latent_norm": np.concatenate(best_latents, axis=0),
        "true_latent_norm": np.concatenate(true_latents, axis=0),
        "sample_rain": np.concatenate(sample_rains, axis=0),
        "ensemble_rain": np.concatenate(mean_rains, axis=0),
        "best_rain": np.concatenate(best_rains, axis=0),
        "true_mu_rain": np.concatenate(true_mu_rains, axis=0),
        "true_rain": np.concatenate(true_rains, axis=0),
        "lr_rain": np.concatenate(lr_rains, axis=0),
        "year": np.concatenate(years).astype(np.int64, copy=False),
        "timestep": np.concatenate(timesteps).astype(np.int64, copy=False),
        "dry_gate": np.concatenate(dry_masks).astype(np.int8, copy=False),
    }
    return summarize_a5_generative_arrays(
        arrays,
        wet_threshold=wet_threshold,
        event_threshold=event_threshold,
    )


def main() -> None:
    args = parse_args()
    gate_config = load_config(args.config)
    if args.device:
        gate_config["device"] = args.device
    set_seed(int(gate_config.get("seed", 42)))
    device = resolve_device(gate_config.get("device", "cuda:0"))
    dry_spec = gate_config["models"]["dry"]
    wet_spec = gate_config["models"]["wet"]
    dry_config = load_config(str(dry_spec["config"]))
    wet_config = load_config(str(wet_spec["config"]))
    if args.device:
        dry_config["device"] = args.device
        wet_config["device"] = args.device
    run_dirs = resolve_run_dirs(gate_config, root=ROOT)
    bundle = load_a5_latent_generative_datasets(wet_config, root=ROOT)
    metadata = bundle.metadata
    latent_stats = latent_stats_from_metadata(metadata)
    dry_checkpoint_path = args.dry_checkpoint or str(dry_spec["checkpoint"])
    wet_checkpoint_path = args.wet_checkpoint or str(wet_spec["checkpoint"])
    dry_model, dry_checkpoint = _load_generator(
        dry_config,
        dry_checkpoint_path,
        device=device,
        metadata=metadata,
    )
    wet_model, wet_checkpoint = _load_generator(
        wet_config,
        wet_checkpoint_path,
        device=device,
        metadata=metadata,
    )
    frozen_backbone = build_frozen_backbone(wet_config, device=device)
    eval_cfg = gate_config.get("validation", {})
    gate_cfg = gate_config.get("gate", {})
    wet_threshold = float(wet_config.get("data", {}).get("wet_threshold", 0.1))
    event_threshold = float(metadata["event_threshold"])
    output = {
        "dry_checkpoint": dry_checkpoint_path,
        "dry_epoch": int(dry_checkpoint.get("epoch", -1)),
        "wet_checkpoint": wet_checkpoint_path,
        "wet_epoch": int(wet_checkpoint.get("epoch", -1)),
        "num_samples": int(args.num_samples),
        "sampling_steps": int(args.sampling_steps),
        "sampling_seed": int(args.sampling_seed),
        "dry_lr_rain_mass_threshold": float(
            gate_cfg.get("dry_lr_rain_mass_threshold", 1.0e-6)
        ),
        "output_tag": args.output_tag,
        "metrics": {},
    }
    for split in [part.strip() for part in args.split.split(",") if part.strip()]:
        loader = _make_loader(
            gate_config,
            bundle.datasets[split],
            batch_size=int(eval_cfg.get("batch_size", 128)),
        )
        metrics = _evaluate_split(
            dry_model=dry_model,
            wet_model=wet_model,
            dry_config=dry_config,
            wet_config=wet_config,
            loader=loader,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            num_samples=int(args.num_samples),
            sampling_steps=int(args.sampling_steps),
            seed=int(args.sampling_seed),
            dry_lr_rain_mass_threshold=float(
                gate_cfg.get("dry_lr_rain_mass_threshold", 1.0e-6)
            ),
            wet_threshold=wet_threshold,
            event_threshold=event_threshold,
        )
        output["metrics"][split] = flatten_a5_latent_generative_metrics(split, metrics)
        if args.save_arrays:
            np.savez_compressed(
                run_dirs["run"] / _tagged_name(f"predictions_{split}", args.output_tag, ".npz"),
                **metrics["arrays"],
            )
            save_a5_generative_preview(
                metrics,
                path=run_dirs["run"] / _tagged_name(f"preview_{split}", args.output_tag, ".png"),
                title=f"{gate_config['run_name']} | {split}",
                max_rows=8 if split != "train" else 4,
            )
    save_json(run_dirs["run"] / _tagged_name("eval_summary", args.output_tag, ".json"), output)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
