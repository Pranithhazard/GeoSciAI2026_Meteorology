#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device, save_config_copy, set_seed
from geosciai2026.data.final_boss import (
    LatentStats,
    RainTransformStats,
    load_final_boss_latent_datasets,
    make_final_boss_event_sampler,
)
from geosciai2026.eval.final_boss import evaluate_final_boss_latent_model
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.final_boss_autoencoder import build_final_boss_autoencoder
from geosciai2026.models.final_boss_latent import build_final_boss_latent_model
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metrics_csv,
)
from geosciai2026.training.engine import count_parameters, move_batch_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train final-boss latent model.")
    parser.add_argument("--config", type=str, default="configs/fb_ddpm_z8.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _loader(config, dataset, *, train: bool):
    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    batch_size = int(
        training_cfg.get("batch_size", 128)
        if train
        else validation_cfg.get("batch_size", training_cfg.get("batch_size", 128))
    )
    sampler = (
        make_final_boss_event_sampler(dataset)
        if train and bool(training_cfg.get("event_sampling", True))
        else None
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=train if sampler is None else False,
        sampler=sampler,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )


def _load_autoencoder(config: dict[str, object], *, device: torch.device):
    ae_cfg = load_config(config["model"]["autoencoder_config"])
    model = build_final_boss_autoencoder(ae_cfg).to(device)
    checkpoint = load_checkpoint(
        config["model"]["autoencoder_checkpoint"], generator=model, map_location=device
    )
    rain_stats = RainTransformStats.from_dict(checkpoint["rain_transform_stats"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, rain_stats


def _load_deterministic_source(
    config: dict[str, object],
    *,
    metadata: dict[str, object],
    device: torch.device,
):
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
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def _save_arrays(metrics: dict[str, object], path: Path, *, limit: int = 128) -> None:
    arrays = metrics["arrays"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        sample_rain=arrays["sample_rain"][:limit],
        ensemble_rain=arrays["ensemble_rain"][:limit],
        best_rain=arrays["best_rain"][:limit],
        true_rain=arrays["true_rain"][:limit],
        year=arrays["year"][:limit],
        timestep=arrays["timestep"][:limit],
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(str(config.get("device", "cuda:0")))
    run_dirs = resolve_run_dirs(config, root=ROOT)

    _, datasets, metadata = load_final_boss_latent_datasets(config, root=ROOT)
    config["model"]["input_channels"] = int(metadata["input_channels"])
    save_config_copy(config, run_dirs["run"] / "config.yaml")
    save_json(run_dirs["run"] / "metadata.json", metadata)
    latent_stats = LatentStats.from_dict(metadata["latent_stats"])
    autoencoder, rain_stats = _load_autoencoder(config, device=device)
    source_model = _load_deterministic_source(config, metadata=metadata, device=device)

    train_loader = _loader(config, datasets["train"], train=True)
    val_loader = _loader(config, datasets.get("val_jja", datasets["val"]), train=False)
    model = build_final_boss_latent_model(config).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(config["training"].get("learning_rate", 5.0e-4)),
        weight_decay=float(config["training"].get("weight_decay", 1.0e-4)),
    )
    start_epoch = 0
    best = float("inf")
    if args.resume:
        checkpoint = load_checkpoint(
            args.resume, generator=model, optimizer_g=optimizer, map_location=device
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
    save_json(
        run_dirs["run"] / "model_summary.json",
        {"model_parameters": count_parameters(model), "device": str(device)},
    )

    variant = str(config["model"].get("variant", "deterministic")).lower()
    source_mode = str(config["model"].get("source_mode", "lr_anchor"))
    history: list[dict[str, float | str]] = []
    grad_clip = config["training"].get("gradient_clip_norm")
    grad_clip = None if grad_clip is None else float(grad_clip)
    for epoch in range(start_epoch, int(config["training"].get("epochs", 120))):
        model.train()
        total = 0.0
        count = 0
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            if variant == "deterministic":
                prediction = model(batch["condition"])["latent_norm"]
                loss = torch.mean(torch.abs(prediction - batch["target_norm"]))
            elif variant == "ddpm":
                loss = model(
                    batch["target_norm"],
                    batch["condition"],
                    event_weight=batch["event_weight"],
                )["loss"]
            elif variant == "si":
                if source_mode == "fg_anchor":
                    if source_model is None:
                        raise ValueError("deterministic_checkpoint is required for fg_anchor")
                    with torch.no_grad():
                        source = source_model(batch["condition"])["latent_norm"]
                else:
                    source = batch["lr_anchor_norm"]
                loss = model(
                    source,
                    batch["target_norm"],
                    batch["condition"],
                    event_weight=batch["event_weight"],
                )["loss"]
            else:
                raise ValueError(f"Unsupported final-boss latent variant: {variant}")
            loss.backward()
            if grad_clip is not None:
                clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total += float(loss.detach().cpu()) * int(batch["target_norm"].shape[0])
            count += int(batch["target_norm"].shape[0])

        metrics = evaluate_final_boss_latent_model(
            model,
            val_loader,
            autoencoder=autoencoder,
            latent_stats=latent_stats,
            rain_stats=rain_stats,
            device=device,
            variant=variant,
            source_mode=source_mode,
            num_samples=int(config.get("validation", {}).get("num_samples", 4)),
            sampling_steps=int(config.get("validation", {}).get("sampling_steps", 25)),
            sampler=str(config.get("validation", {}).get("sampler", "ddim")),
            si_integrator=str(config.get("validation", {}).get("si_integrator", "em")),
            si_sigma_sample=config.get("validation", {}).get("si_sigma_sample"),
            deterministic_source_model=source_model,
        )
        row = {
            "epoch": float(epoch),
            "phase": f"final_boss_{variant}",
            "train_generator_loss": total / max(count, 1),
            "train_critic_loss": float("nan"),
            "val_full_rmse": metrics["sample_rain"]["rmse"],
            "val_jja_rmse": metrics["ensemble_rain"]["rmse"],
        }
        history.append(row)
        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        checkpoint_metrics = {
            "val_sample_rain_rmse": float(metrics["sample_rain"]["rmse"]),
            "val_ensemble_rain_rmse": float(metrics["ensemble_rain"]["rmse"]),
            "val_best_rain_rmse": float(metrics["best_rain"]["rmse"]),
        }
        extras = {"metadata": metadata, "rain_transform_stats": rain_stats.to_dict()}
        save_checkpoint(
            run_dirs["models"] / "last.pt",
            generator=model,
            critic=None,
            optimizer_g=optimizer,
            optimizer_c=None,
            epoch=epoch,
            metrics=checkpoint_metrics,
            config=config,
            normalization_stats=metadata["latent_stats"],
            extras=extras,
        )
        if checkpoint_metrics["val_ensemble_rain_rmse"] < best:
            best = checkpoint_metrics["val_ensemble_rain_rmse"]
            save_checkpoint(
                run_dirs["models"] / "best_jja_rain_rmse.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats=metadata["latent_stats"],
                extras=extras,
            )
            _save_arrays(metrics, run_dirs["run"] / "predictions.npz")
        save_json(run_dirs["run"] / "summary.json", {"epoch": epoch, "best_rain_rmse": best})
        print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
