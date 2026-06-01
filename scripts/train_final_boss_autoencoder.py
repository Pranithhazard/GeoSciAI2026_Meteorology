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
from geosciai2026.data.final_boss import prepare_final_boss_autoencoder_datasets
from geosciai2026.data.splits import manifest_to_dict
from geosciai2026.eval.final_boss import evaluate_final_boss_autoencoder
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.final_boss_autoencoder import build_final_boss_autoencoder
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metric_plot,
    save_metrics_csv,
)
from geosciai2026.training.engine import count_parameters, move_batch_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train final-boss HR-rain autoencoder.")
    parser.add_argument("--config", type=str, default="configs/fb_ae_sat_z8.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _kl(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    return -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp()).sum(dim=(1, 2, 3)).mean()


def _reconstruction_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    alpha: float,
    weight_max: float,
    mse_weight: float,
) -> torch.Tensor:
    weight = 1.0 + float(alpha) * torch.clamp(target, min=0.0, max=float(weight_max))
    l1 = torch.mean(weight * torch.abs(prediction - target))
    mse = torch.mean(weight * (prediction - target) ** 2)
    return l1 + float(mse_weight) * mse


def _save_preview(metrics: dict[str, object], path: Path) -> None:
    arrays = metrics["arrays"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        prediction=arrays["prediction"][:8],
        target=arrays["target"][:8],
        latent=arrays["latent"][:8],
        year=arrays["year"][:8],
        timestep=arrays["timestep"][:8],
    )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(str(config.get("device", "cuda:0")))
    run_dirs = resolve_run_dirs(config, root=ROOT)

    _, manifests, norm_stats, rain_stats, datasets = prepare_final_boss_autoencoder_datasets(
        config,
        root=ROOT,
    )
    save_config_copy(config, run_dirs["run"] / "config.yaml")
    save_json(run_dirs["run"] / "normalization_stats.json", norm_stats.to_dict())
    save_json(run_dirs["run"] / "rain_transform_stats.json", rain_stats.to_dict())
    save_json(
        run_dirs["run"] / "split_manifest.json",
        {name: manifest_to_dict(refs) for name, refs in manifests.items() if name != "hidden_eval"},
    )

    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    train_loader = DataLoader(
        datasets["train"],
        batch_size=int(training_cfg.get("batch_size", 64)),
        shuffle=True,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )
    val_loader = DataLoader(
        datasets["val"],
        batch_size=int(validation_cfg.get("batch_size", training_cfg.get("batch_size", 64))),
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )

    model = build_final_boss_autoencoder(config).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 1.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    start_epoch = 0
    best_jja = float("inf")
    history: list[dict[str, float | str]] = []
    if args.resume:
        checkpoint = load_checkpoint(
            args.resume, generator=model, optimizer_g=optimizer, map_location=device
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1

    save_json(
        run_dirs["run"] / "model_summary.json",
        {"model_parameters": count_parameters(model), "device": str(device)},
    )

    grad_clip = training_cfg.get("gradient_clip_norm")
    grad_clip = None if grad_clip is None else float(grad_clip)
    beta = float(training_cfg.get("beta", 0.0))
    history_fields = [
        "epoch",
        "phase",
        "train_generator_loss",
        "train_critic_loss",
        "val_full_rmse",
        "val_jja_rmse",
    ]
    for epoch in range(start_epoch, int(training_cfg.get("epochs", 80))):
        model.train()
        total = 0.0
        count = 0
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model(batch["x_lograin_norm"], batch["z_hr"])
            loss = _reconstruction_loss(
                output["recon_norm"],
                batch["x_lograin_norm"],
                alpha=float(training_cfg.get("event_weight_alpha", 1.0)),
                weight_max=float(training_cfg.get("event_weight_max", 5.0)),
                mse_weight=float(training_cfg.get("mse_weight", 0.1)),
            )
            if model.variant == "vae" and beta > 0.0:
                loss = loss + beta * _kl(output["mu"], output["logvar"])
            loss.backward()
            if grad_clip is not None:
                clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total += float(loss.detach().cpu()) * int(batch["x_lograin_norm"].shape[0])
            count += int(batch["x_lograin_norm"].shape[0])

        metrics = evaluate_final_boss_autoencoder(
            model,
            val_loader,
            device=device,
            rain_stats=rain_stats,
        )
        row = {
            "epoch": float(epoch),
            "phase": "final_boss_autoencoder",
            "train_generator_loss": total / max(count, 1),
            "train_critic_loss": float("nan"),
            "val_full_rmse": metrics["full"]["rmse"],
            "val_jja_rmse": metrics["jja"]["rmse"],
        }
        for field in history_fields:
            row.setdefault(field, float("nan"))
        history.append(row)
        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        save_metric_plot(history, run_dirs["run"] / "metrics.png")
        checkpoint_metrics = {
            "val_full_rmse": float(row["val_full_rmse"]),
            "val_jja_rmse": float(row["val_jja_rmse"]),
        }
        extras = {"rain_transform_stats": rain_stats.to_dict()}
        save_checkpoint(
            run_dirs["models"] / "last.pt",
            generator=model,
            critic=None,
            optimizer_g=optimizer,
            optimizer_c=None,
            epoch=epoch,
            metrics=checkpoint_metrics,
            config=config,
            normalization_stats=norm_stats.to_dict(),
            extras=extras,
        )
        if float(row["val_jja_rmse"]) < best_jja:
            best_jja = float(row["val_jja_rmse"])
            save_checkpoint(
                run_dirs["models"] / "best_jja_rmse.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats=norm_stats.to_dict(),
                extras=extras,
            )
            _save_preview(metrics, run_dirs["run"] / "best_jja_preview.npz")
        save_json(run_dirs["run"] / "summary.json", {"epoch": epoch, "best_jja_rmse": best_jja})
        print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
