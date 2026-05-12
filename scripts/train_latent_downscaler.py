#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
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
from geosciai2026.data.latent_downscaling import (
    LatentTargetStats,
    load_latent_downscaling_datasets,
    make_event_balanced_sampler,
)
from geosciai2026.eval.latent_downscaling import (
    choose_preview_index,
    evaluate_latent_downscaler,
    flatten_latent_downscaling_metrics,
    save_latent_downscaling_preview,
)
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.latent_downscaler import build_latent_downscaler
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metrics_csv,
)
from geosciai2026.training.engine import count_parameters, move_batch_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train LR-to-A5 latent downscaler.")
    parser.add_argument("--config", type=str, default="configs/ld0_a5_resnet_current_lrrain.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _row_defaults(epoch: int) -> dict[str, float | str]:
    return {
        "epoch": float(epoch),
        "phase": "latent_downscaling",
        "train_generator_loss": float("nan"),
        "train_critic_loss": float("nan"),
        "train_latent_l1": float("nan"),
        "train_weighted_latent_l1": float("nan"),
        "val_full_rmse": float("nan"),
        "val_jja_rmse": float("nan"),
        "val_full_latent_l1": float("nan"),
        "val_jja_latent_l1": float("nan"),
        "val_event_latent_l1": float("nan"),
        "val_event_jja_latent_l1": float("nan"),
        "val_full_tail_latent_l1": float("nan"),
        "val_jja_tail_latent_l1": float("nan"),
        "val_event_tail_latent_l1": float("nan"),
        "val_event_jja_tail_latent_l1": float("nan"),
        "val_full_latent_rmse": float("nan"),
        "val_jja_latent_rmse": float("nan"),
        "val_full_latent_corr": float("nan"),
        "val_jja_latent_corr": float("nan"),
        "val_full_rain_rmse": float("nan"),
        "val_jja_rain_rmse": float("nan"),
        "val_event_rain_rmse": float("nan"),
        "val_event_jja_rain_rmse": float("nan"),
        "val_full_rain_occurrence_f1": float("nan"),
        "val_jja_rain_occurrence_f1": float("nan"),
    }


def _fill_row(row: dict[str, float | str], flat: dict[str, float]) -> None:
    for key, value in flat.items():
        row[key] = float(value)
    row["val_full_rmse"] = row["val_full_latent_l1"]
    row["val_jja_rmse"] = row["val_jja_latent_l1"]


def _save_predictions(metrics: dict[str, Any], path: Path, *, limit: int = 256) -> None:
    arrays = metrics["arrays"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        pred_latent=arrays["pred_latent"][:limit],
        true_latent=arrays["true_latent"][:limit],
        pred_latent_norm=arrays["pred_latent_norm"][:limit],
        true_latent_norm=arrays["true_latent_norm"][:limit],
        pred_rain=arrays["pred_rain"][:limit],
        true_mu_rain=arrays["true_mu_rain"][:limit],
        true_rain=arrays["true_rain"][:limit],
        year=arrays["year"][:limit],
        timestep=arrays["timestep"][:limit],
    )


def _save_latent_metric_plot(history: list[dict[str, float | str]], path: Path) -> None:
    if not history:
        return
    epochs = [float(row["epoch"]) for row in history]
    path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), constrained_layout=True)
    axes[0].plot(
        epochs,
        [float(row["train_latent_l1"]) for row in history],
        label="train latent L1",
    )
    if any("train_weighted_latent_l1" in row for row in history):
        axes[0].plot(
            epochs,
            [float(row.get("train_weighted_latent_l1", float("nan"))) for row in history],
            label="train weighted latent L1",
        )
    axes[0].set_title("Training Latent Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("L1")
    axes[0].legend()

    axes[1].plot(
        epochs,
        [float(row["val_full_latent_l1"]) for row in history],
        label="val full latent L1",
    )
    axes[1].plot(
        epochs,
        [float(row["val_jja_latent_l1"]) for row in history],
        label="val JJA latent L1",
    )
    axes[1].plot(
        epochs,
        [float(row["val_event_jja_latent_l1"]) for row in history],
        label="val JJA event latent L1",
    )
    if any("val_event_jja_tail_latent_l1" in row for row in history):
        axes[1].plot(
            epochs,
            [float(row.get("val_event_jja_tail_latent_l1", float("nan"))) for row in history],
            label="val JJA event tail latent L1",
        )
    axes[1].set_title("Validation Latent L1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("L1")
    axes[1].legend()

    fig.savefig(path, dpi=160)
    plt.close(fig)


def _loss_config(training_cfg: dict[str, Any]) -> dict[str, Any]:
    loss_cfg = training_cfg.get("loss", "l1")
    if isinstance(loss_cfg, str):
        return {"name": loss_cfg}
    return dict(loss_cfg)


def _latent_losses(
    prediction: torch.Tensor,
    target: torch.Tensor,
    loss_cfg: dict[str, Any],
) -> dict[str, torch.Tensor]:
    abs_error = torch.abs(prediction - target)
    plain_l1 = abs_error.mean()
    loss_name = str(loss_cfg.get("name", "l1")).lower()
    if loss_name == "l1":
        weighted_l1 = plain_l1
    elif loss_name == "tail_weighted_l1":
        tail_mode = str(loss_cfg.get("tail_weight_mode", "abs_target")).lower()
        if tail_mode != "abs_target":
            raise ValueError(f"Unsupported latent downscaling tail_weight_mode: {tail_mode}")
        alpha = float(loss_cfg.get("tail_weight_alpha", 2.0))
        max_weight = loss_cfg.get("tail_weight_max", None)
        weight = 1.0 + alpha * torch.abs(target)
        if max_weight is not None:
            weight = torch.clamp(weight, max=float(max_weight))
        weighted_l1 = (weight * abs_error).mean()
    else:
        raise ValueError(f"Unsupported latent downscaling loss: {loss_name}")
    return {"latent_l1": plain_l1, "weighted_latent_l1": weighted_l1}


def _train_epoch(
    model,
    loader: DataLoader,
    optimizer,
    *,
    device: torch.device,
    gradient_clip_norm: float | None,
    loss_cfg: dict[str, Any],
) -> dict[str, float]:
    model.train()
    total_l1 = 0.0
    total_weighted_l1 = 0.0
    sample_count = 0
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        pred_norm = model(batch["condition"])["latent_norm"]
        losses = _latent_losses(pred_norm, batch["target_norm"], loss_cfg)
        loss = losses["weighted_latent_l1"]
        loss.backward()
        if gradient_clip_norm is not None:
            clip_grad_norm_(model.parameters(), gradient_clip_norm)
        optimizer.step()
        batch_size = int(pred_norm.size(0))
        total_l1 += float(losses["latent_l1"].detach().cpu()) * batch_size
        total_weighted_l1 += float(losses["weighted_latent_l1"].detach().cpu()) * batch_size
        sample_count += batch_size
    return {
        "latent_l1": total_l1 / max(sample_count, 1),
        "weighted_latent_l1": total_weighted_l1 / max(sample_count, 1),
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:0"))
    run_dirs = resolve_run_dirs(config, root=ROOT)

    _, datasets, metadata = load_latent_downscaling_datasets(config, root=ROOT)
    config["model"]["input_channels"] = int(metadata["input_channels"])
    save_config_copy(config, run_dirs["run"] / "config.yaml")

    train_dataset = datasets["train"]
    val_dataset = datasets["val"]
    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    sampler_cfg = config.get("event_sampling", {})
    sampler = None
    shuffle = True
    if bool(sampler_cfg.get("enabled", True)):
        sampler = make_event_balanced_sampler(
            train_dataset,
            event_fraction=float(sampler_cfg.get("event_fraction", 0.5)),
        )
        shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training_cfg.get("batch_size", 128)),
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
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

    model = build_latent_downscaler(config).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 5.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    frozen_backbone = build_frozen_backbone(config, device=device)
    latent_stats = LatentTargetStats.from_dict(metadata["latent_target_stats"])
    preview_index = choose_preview_index(datasets.get("val_jja", val_dataset))
    preview_dataset = datasets.get("val_jja", val_dataset)
    preview_sample = preview_dataset[preview_index]

    start_epoch = 0
    best_full_l1 = float("inf")
    best_jja_l1 = float("inf")
    best_event_jja_l1 = float("inf")
    best_jja_tail_l1 = float("inf")
    best_event_jja_tail_l1 = float("inf")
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
        best_full_l1 = float(metrics.get("val_full_latent_l1", best_full_l1))
        best_jja_l1 = float(metrics.get("val_jja_latent_l1", best_jja_l1))
        best_event_jja_l1 = float(
            metrics.get("val_event_jja_latent_l1", best_event_jja_l1)
        )
        best_jja_tail_l1 = float(
            metrics.get("val_jja_tail_latent_l1", best_jja_tail_l1)
        )
        best_event_jja_tail_l1 = float(
            metrics.get("val_event_jja_tail_latent_l1", best_event_jja_tail_l1)
        )

    save_json(
        run_dirs["run"] / "model_summary.json",
        {
            "model_parameters": count_parameters(model),
            "metadata": metadata,
            "train_windows": len(train_dataset),
            "val_windows": len(val_dataset),
            "device": str(device),
            "preview": {
                "split": "val_jja" if "val_jja" in datasets else "val",
                "dataset_index": int(preview_index),
                "year": int(preview_sample["year"].item()),
                "timestep": int(preview_sample["timestep"].item()),
            },
        },
    )
    save_json(run_dirs["run"] / "latent_target_stats.json", metadata["latent_target_stats"])

    epochs = int(training_cfg.get("epochs", 200))
    gradient_clip_norm = training_cfg.get("gradient_clip_norm")
    gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)
    loss_cfg = _loss_config(training_cfg)
    wet_threshold = float(config.get("data", {}).get("wet_threshold", 0.1))
    jja_slice = slice(int(config["split"]["jja_start"]), int(config["split"]["jja_stop"]))

    for epoch in range(start_epoch, epochs):
        train_metrics = _train_epoch(
            model,
            train_loader,
            optimizer,
            device=device,
            gradient_clip_norm=gradient_clip_norm,
            loss_cfg=loss_cfg,
        )
        eval_metrics = evaluate_latent_downscaler(
            model,
            val_loader,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            wet_threshold=wet_threshold,
            jja_slice=jja_slice,
            event_threshold=float(metadata["event_threshold"]),
            tail_abs_threshold=float(metadata["tail_abs_threshold"]),
        )
        flat = flatten_latent_downscaling_metrics(eval_metrics)
        row = _row_defaults(epoch)
        row["train_generator_loss"] = train_metrics["weighted_latent_l1"]
        row["train_latent_l1"] = train_metrics["latent_l1"]
        row["train_weighted_latent_l1"] = train_metrics["weighted_latent_l1"]
        _fill_row(row, flat)
        history.append(row)

        metrics_for_checkpoint = {key: float(value) for key, value in row.items() if key != "phase"}
        extras = {"latent_target_stats": metadata["latent_target_stats"], "metadata": metadata}
        save_checkpoint(
            run_dirs["models"] / "last.pt",
            generator=model,
            critic=None,
            optimizer_g=optimizer,
            optimizer_c=None,
            epoch=epoch,
            metrics=metrics_for_checkpoint,
            config=config,
            normalization_stats=metadata["latent_target_stats"],
            extras=extras,
        )
        if float(row["val_full_latent_l1"]) < best_full_l1:
            best_full_l1 = float(row["val_full_latent_l1"])
            save_checkpoint(
                run_dirs["models"] / "best_full_latent_l1.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_for_checkpoint,
                config=config,
                normalization_stats=metadata["latent_target_stats"],
                extras=extras,
            )
        if float(row["val_jja_latent_l1"]) < best_jja_l1:
            best_jja_l1 = float(row["val_jja_latent_l1"])
            save_checkpoint(
                run_dirs["models"] / "best_jja_latent_l1.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_for_checkpoint,
                config=config,
                normalization_stats=metadata["latent_target_stats"],
                extras=extras,
            )
            _save_predictions(eval_metrics, run_dirs["run"] / "predictions.npz")
        if float(row["val_event_jja_latent_l1"]) < best_event_jja_l1:
            best_event_jja_l1 = float(row["val_event_jja_latent_l1"])
            save_checkpoint(
                run_dirs["models"] / "best_jja_event_latent_l1.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_for_checkpoint,
                config=config,
                normalization_stats=metadata["latent_target_stats"],
                extras=extras,
            )
        if float(row["val_jja_tail_latent_l1"]) < best_jja_tail_l1:
            best_jja_tail_l1 = float(row["val_jja_tail_latent_l1"])
            save_checkpoint(
                run_dirs["models"] / "best_jja_tail_latent_l1.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_for_checkpoint,
                config=config,
                normalization_stats=metadata["latent_target_stats"],
                extras=extras,
            )
        if float(row["val_event_jja_tail_latent_l1"]) < best_event_jja_tail_l1:
            best_event_jja_tail_l1 = float(row["val_event_jja_tail_latent_l1"])
            save_checkpoint(
                run_dirs["models"] / "best_jja_event_tail_latent_l1.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_for_checkpoint,
                config=config,
                normalization_stats=metadata["latent_target_stats"],
                extras=extras,
            )

        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        _save_latent_metric_plot(history, run_dirs["run"] / "metrics.png")
        save_latent_downscaling_preview(
            model,
            preview_sample,
            frozen_backbone=frozen_backbone,
            latent_stats=latent_stats,
            device=device,
            path=run_dirs["run"] / "preview.png",
            epoch=epoch,
            val_metric=float(row["val_jja_latent_l1"]),
        )

        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_latent_l1": train_metrics["latent_l1"],
                    "train_weighted_latent_l1": train_metrics["weighted_latent_l1"],
                    "val_full_latent_l1": row["val_full_latent_l1"],
                    "val_jja_latent_l1": row["val_jja_latent_l1"],
                    "val_event_jja_latent_l1": row["val_event_jja_latent_l1"],
                    "val_event_jja_tail_latent_l1": row[
                        "val_event_jja_tail_latent_l1"
                    ],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
