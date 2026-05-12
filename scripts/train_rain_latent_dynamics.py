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
from torch import optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cache_rain_latents import build_frozen_backbone

from geosciai2026.config import load_config, resolve_device, save_config_copy, set_seed
from geosciai2026.data.rain_latent_dynamics import load_rain_latent_window_datasets
from geosciai2026.eval.rain_latent_dynamics import (
    evaluate_rain_latent_dynamics,
    flatten_eval_metrics,
    rollout_rain_latent_dynamics,
)
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.rain_latent_dynamics import (
    PersistenceRainLatentDynamics,
    build_rain_latent_dynamics_model,
)
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metric_plot,
    save_metrics_csv,
)
from geosciai2026.training.engine import count_parameters, move_batch_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train rain latent dynamics on frozen A5-O mu fields."
    )
    parser.add_argument("--config", type=str, default="configs/rain_latent_dyn_convgru_a5.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _row_defaults(epoch: int) -> dict[str, float | str]:
    return {
        "epoch": float(epoch),
        "phase": "rain_latent_dynamics",
        "train_generator_loss": float("nan"),
        "train_critic_loss": float("nan"),
        "train_latent_mse": float("nan"),
        "val_full_rmse": float("nan"),
        "val_jja_rmse": float("nan"),
        "val_full_latent_rmse": float("nan"),
        "val_jja_latent_rmse": float("nan"),
        "val_full_latent_mae": float("nan"),
        "val_jja_latent_mae": float("nan"),
        "val_full_latent_corr": float("nan"),
        "val_jja_latent_corr": float("nan"),
        "val_full_rain_rmse": float("nan"),
        "val_jja_rain_rmse": float("nan"),
        "val_full_rain_occurrence_f1": float("nan"),
        "val_jja_rain_occurrence_f1": float("nan"),
        "val_full_latent_skill_vs_persistence": float("nan"),
        "val_jja_latent_skill_vs_persistence": float("nan"),
    }


def _fill_row(row: dict[str, float | str], flat: dict[str, float]) -> None:
    for key, value in flat.items():
        row[key] = float(value)
    row["val_full_rmse"] = row["val_full_latent_rmse"]
    row["val_jja_rmse"] = row["val_jja_latent_rmse"]


def _save_predictions(metrics: dict[str, Any], path: Path, *, limit: int = 256) -> None:
    arrays = metrics["arrays"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        pred_latent=arrays["pred_latent"][:limit],
        true_latent=arrays["true_latent"][:limit],
        pred_rain=arrays["pred_rain"][:limit],
        true_mu_rain=arrays["true_mu_rain"][:limit],
        true_rain=arrays["true_rain"][:limit],
        year=arrays["year"][:limit],
        timestep=arrays["timestep"][:limit],
    )


def _save_rollouts(rollouts: dict[str, Any], path: Path) -> None:
    payload: dict[str, np.ndarray] = {}
    for horizon, item in rollouts.items():
        for key, value in item["arrays"].items():
            payload[f"h{horizon}_{key}"] = value
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:0"))
    run_dirs = resolve_run_dirs(config, root=ROOT)
    save_config_copy(config, run_dirs["run"] / "config.yaml")

    _, datasets = load_rain_latent_window_datasets(config, root=ROOT)
    train_dataset = datasets["train"]
    val_dataset = datasets["val"]
    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training_cfg.get("batch_size", 128)),
        shuffle=True,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(validation_cfg.get("batch_size", training_cfg.get("batch_size", 128))),
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )

    model = build_rain_latent_dynamics_model(config).to(device)
    if isinstance(model, PersistenceRainLatentDynamics):
        raise ValueError("Use eval_rain_latent_dynamics.py for the persistence baseline.")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 5.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    frozen_backbone = build_frozen_backbone(config, device=device)
    persistence = PersistenceRainLatentDynamics().to(device)
    persistence_metrics = evaluate_rain_latent_dynamics(
        persistence,
        val_loader,
        frozen_backbone=frozen_backbone,
        device=device,
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
        jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
    )

    start_epoch = 0
    best_full = float("inf")
    best_jja = float("inf")
    history: list[dict[str, float | str]] = []
    if args.resume:
        checkpoint = load_checkpoint(
            args.resume,
            generator=model,
            optimizer_g=optimizer,
            map_location=device,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        metrics = checkpoint.get("metrics", {})
        best_full = float(metrics.get("val_full_latent_rmse", best_full))
        best_jja = float(metrics.get("val_jja_latent_rmse", best_jja))

    save_json(
        run_dirs["run"] / "model_summary.json",
        {
            "model_parameters": count_parameters(model),
            "variant": config["model"].get("variant"),
            "train_windows": len(train_dataset),
            "val_windows": len(val_dataset),
            "device": str(device),
        },
    )

    epochs = int(training_cfg.get("epochs", 100))
    patience = training_cfg.get("early_stop_patience")
    patience = None if patience is None else int(patience)
    gradient_clip_norm = training_cfg.get("gradient_clip_norm")
    gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)
    bad_epochs = 0

    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        batch_count = 0
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(batch["history"])
            loss = torch.mean((pred - batch["target"]) ** 2)
            loss.backward()
            if gradient_clip_norm is not None:
                clip_grad_norm_(model.parameters(), gradient_clip_norm)
            optimizer.step()
            total_loss += float(loss.detach().item())
            batch_count += 1

        metrics = evaluate_rain_latent_dynamics(
            model,
            val_loader,
            frozen_backbone=frozen_backbone,
            device=device,
            wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
            jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
        )
        flat = flatten_eval_metrics(metrics, persistence_metrics=persistence_metrics)
        row = _row_defaults(epoch)
        row["train_generator_loss"] = total_loss / max(batch_count, 1)
        row["train_latent_mse"] = row["train_generator_loss"]
        _fill_row(row, flat)
        history.append(row)
        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        save_metric_plot(history, run_dirs["run"] / "metrics.png")

        checkpoint_metrics = {key: value for key, value in row.items() if isinstance(value, float)}
        save_checkpoint(
            run_dirs["models"] / "last.pt",
            generator=model,
            critic=None,
            optimizer_g=optimizer,
            optimizer_c=None,
            epoch=epoch,
            metrics=checkpoint_metrics,
            config=config,
            normalization_stats={},
        )
        if row["val_full_latent_rmse"] < best_full:
            best_full = float(row["val_full_latent_rmse"])
            save_checkpoint(
                run_dirs["models"] / "best_full1998_latent_rmse.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats={},
            )
        if row["val_jja_latent_rmse"] < best_jja:
            best_jja = float(row["val_jja_latent_rmse"])
            bad_epochs = 0
            save_checkpoint(
                run_dirs["models"] / "best_jja_latent_rmse.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats={},
            )
            _save_predictions(metrics, run_dirs["run"] / "predictions.npz")
        else:
            bad_epochs += 1

        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": row["train_generator_loss"],
                    "val_full_latent_rmse": row["val_full_latent_rmse"],
                    "val_jja_latent_rmse": row["val_jja_latent_rmse"],
                    "val_jja_skill_vs_persistence": row["val_jja_latent_skill_vs_persistence"],
                    "bad_epochs": bad_epochs,
                },
                indent=2,
            )
        )
        if patience is not None and bad_epochs >= patience:
            print(f"Early stopping triggered after {bad_epochs} epochs without JJA improvement.")
            break

    rollouts = rollout_rain_latent_dynamics(
        model,
        val_dataset,
        frozen_backbone=frozen_backbone,
        device=device,
        horizons=tuple(int(v) for v in config.get("rollout", {}).get("horizons", [1, 2, 4, 8])),
        max_windows=int(config.get("rollout", {}).get("max_windows", 512)),
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
    )
    _save_rollouts(rollouts, run_dirs["run"] / "rollouts.npz")
    save_json(
        run_dirs["run"] / "summary.json",
        {
            "best_full_latent_rmse": best_full,
            "best_jja_latent_rmse": best_jja,
            "epochs_completed": len(history),
            "rollout_metrics": {
                horizon: {"latent": item["latent"], "rain": item["rain"]}
                for horizon, item in rollouts.items()
            },
        },
    )


if __name__ == "__main__":
    main()
