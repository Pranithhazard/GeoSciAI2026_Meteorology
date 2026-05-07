#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import optim
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device, save_config_copy, set_seed
from geosciai2026.data import (
    LR_CHANNEL_ORDER,
    LR_CHANNEL_ORDER_NO_RAIN,
    build_rain_event_datasets,
    compute_lograin_stats,
    manifest_to_dict,
    normalize_lograin,
    prepare_pixel_diffusion_datasets,
)
from geosciai2026.eval.pixel_diffusion import evaluate_pixel_base
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models import PixelBaseUNet
from geosciai2026.training import count_parameters
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metric_plot,
    save_metrics_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train event-only direct pixel U-Net.")
    parser.add_argument("--config", type=str, default="configs/pixel_event_unet_v1.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _lr_channels(config: dict[str, object]) -> int:
    channel_order = (
        LR_CHANNEL_ORDER
        if bool(config["model"].get("use_lr_rain", True))
        else LR_CHANNEL_ORDER_NO_RAIN
    )
    return len(channel_order)


def _build_model(config: dict[str, object]) -> PixelBaseUNet:
    model_cfg = config["model"]
    return PixelBaseUNet(
        lr_channels=_lr_channels(config),
        temporal_window=int(model_cfg.get("temporal_window", 8)),
        base_channels=int(model_cfg.get("base_channels", 48)),
        dropout=float(model_cfg.get("dropout", 0.05)),
    )


def _row(epoch: int) -> dict[str, float | str]:
    return {
        "epoch": float(epoch),
        "phase": "pixel_event_unet",
        "train_generator_loss": float("nan"),
        "train_lograin_loss": float("nan"),
        "val_full_rmse": float("nan"),
        "val_jja_rmse": float("nan"),
        "val_event_rmse": float("nan"),
        "val_jja_event_rmse": float("nan"),
        "val_full_log_rmse": float("nan"),
        "val_jja_log_rmse": float("nan"),
        "val_event_log_rmse": float("nan"),
        "val_jja_event_log_rmse": float("nan"),
        "val_full_wet_fraction_bias": float("nan"),
        "val_jja_wet_fraction_bias": float("nan"),
        "val_event_wet_fraction_bias": float("nan"),
        "val_jja_event_wet_fraction_bias": float("nan"),
        "val_full_occurrence_f1": float("nan"),
        "val_jja_occurrence_f1": float("nan"),
        "val_event_occurrence_f1": float("nan"),
        "val_jja_event_occurrence_f1": float("nan"),
        "val_full_max_rain_bias": float("nan"),
        "val_jja_max_rain_bias": float("nan"),
        "val_event_max_rain_bias": float("nan"),
        "val_jja_event_max_rain_bias": float("nan"),
    }


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _weighted_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    y_hr: torch.Tensor,
    *,
    wet_threshold: float,
    wet_weight: float,
    intensity_weight: float,
) -> torch.Tensor:
    loss = F.huber_loss(pred, target, reduction="none")
    weights = torch.ones_like(loss)
    weights = torch.where(y_hr >= float(wet_threshold), weights * float(wet_weight), weights)
    if float(intensity_weight) > 0.0:
        weights = weights + float(intensity_weight) * torch.log1p(torch.clamp(y_hr, min=0.0))
    return (loss * weights).mean()


def _save_preview(metrics: dict[str, object], out_path: Path) -> None:
    arrays = metrics["arrays"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        prediction=arrays["prediction"][:4].astype(np.float32, copy=False),
        target=arrays["target"][:4].astype(np.float32, copy=False),
        year=arrays["year"][:4],
        timestep=arrays["timestep"][:4],
    )


def _make_loader(dataset, config: dict[str, object], *, batch_size: int, shuffle: bool):
    dataloader_cfg = config.get("dataloader", {})
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=int(dataloader_cfg.get("num_workers", 0)),
        pin_memory=bool(dataloader_cfg.get("pin_memory", True)),
    )


def _evaluate_all(
    model: PixelBaseUNet,
    loaders: dict[str, DataLoader],
    *,
    device: torch.device,
    rain_stats,
    config: dict[str, object],
) -> dict[str, object]:
    wet_threshold = float(config.get("data", {}).get("wet_threshold", 0.1))
    jja_slice = slice(config["split"]["jja_start"], config["split"]["jja_stop"])
    return {
        name: evaluate_pixel_base(
            model,
            loader,
            device=device,
            stats=rain_stats,
            wet_threshold=wet_threshold,
            jja_slice=jja_slice,
        )
        for name, loader in loaders.items()
    }


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:1"))
    amp_enabled = bool(config.get("amp", False))
    run_dirs = resolve_run_dirs(config, root=ROOT)

    _, manifests, norm_stats, datasets = prepare_pixel_diffusion_datasets(config, root=ROOT)
    event_cfg = config.get("event_filter", {})
    event_threshold, event_datasets = build_rain_event_datasets(
        datasets,
        top_fraction=float(event_cfg.get("top_fraction", 0.25)),
    )
    train_dataset = event_datasets["train"]
    rain_stats = compute_lograin_stats(datasets["train"])

    save_config_copy(config, run_dirs["run"] / "config.yaml")
    save_json(run_dirs["run"] / "normalization_stats.json", norm_stats.to_dict())
    save_json(run_dirs["run"] / "rain_transform_stats.json", rain_stats.to_dict())
    save_json(
        run_dirs["run"] / "event_filter.json",
        {
            "method": "train_top_fraction_by_rain_mass",
            "top_fraction": float(event_cfg.get("top_fraction", 0.25)),
            "threshold": event_threshold,
            "counts": {name: len(ds) for name, ds in event_datasets.items()},
        },
    )
    save_json(
        run_dirs["run"] / "split_manifest.json",
        {name: manifest_to_dict(refs) for name, refs in manifests.items()},
    )

    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    batch_size = int(training_cfg.get("batch_size", 16))
    val_batch_size = int(validation_cfg.get("batch_size", batch_size))
    train_loader = _make_loader(train_dataset, config, batch_size=batch_size, shuffle=True)
    val_loaders = {
        "val": _make_loader(datasets["val"], config, batch_size=val_batch_size, shuffle=False),
        "event_val": _make_loader(
            event_datasets["val"], config, batch_size=val_batch_size, shuffle=False
        ),
        "val_jja": _make_loader(
            datasets["val_jja"], config, batch_size=val_batch_size, shuffle=False
        ),
        "event_val_jja": _make_loader(
            event_datasets["val_jja"], config, batch_size=val_batch_size, shuffle=False
        ),
    }

    model = _build_model(config).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 1.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=bool(amp_enabled and device.type == "cuda"))
    model_summary = {
        "model_parameters": count_parameters(model),
        "device": str(device),
        "event_threshold": event_threshold,
        "event_counts": {name: len(ds) for name, ds in event_datasets.items()},
        "rain_transform_stats": rain_stats.to_dict(),
    }
    save_json(run_dirs["run"] / "model_summary.json", model_summary)
    print(json.dumps(model_summary, indent=2))

    start_epoch = 0
    best_full = float("inf")
    best_event = float("inf")
    best_jja_event = float("inf")
    history: list[dict[str, float | str]] = []
    if args.resume:
        checkpoint = load_checkpoint(
            args.resume,
            generator=model,
            optimizer_g=optimizer,
            map_location=device,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1

    epochs = int(training_cfg.get("epochs", 100))
    patience = training_cfg.get("early_stop_patience")
    patience = None if patience is None else int(patience)
    bad_epochs = 0
    grad_clip = training_cfg.get("gradient_clip_norm")
    grad_clip = None if grad_clip is None else float(grad_clip)
    wet_threshold = float(config.get("data", {}).get("wet_threshold", 0.1))
    wet_weight = float(training_cfg.get("wet_weight", 4.0))
    intensity_weight = float(training_cfg.get("intensity_weight", 0.0))

    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        batches = 0
        for batch in train_loader:
            batch = _move_batch(batch, device)
            target_s = normalize_lograin(batch["y_hr"], rain_stats)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, amp_enabled):
                pred_s = model(batch["x_lr"], batch["z_hr"])["base_s"]
                loss = _weighted_huber_loss(
                    pred_s,
                    target_s,
                    batch["y_hr"],
                    wet_threshold=wet_threshold,
                    wet_weight=wet_weight,
                    intensity_weight=intensity_weight,
                )
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if grad_clip is not None:
                    scaler.unscale_(optimizer)
                    clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip is not None:
                    clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total_loss += float(loss.detach().item())
            batches += 1

        metrics = _evaluate_all(
            model,
            val_loaders,
            device=device,
            rain_stats=rain_stats,
            config=config,
        )
        row = _row(epoch)
        row.update(
            {
                "train_generator_loss": total_loss / max(batches, 1),
                "train_lograin_loss": total_loss / max(batches, 1),
                "val_full_rmse": metrics["val"]["full"]["rmse"],
                "val_jja_rmse": metrics["val"]["jja"]["rmse"],
                "val_event_rmse": metrics["event_val"]["full"]["rmse"],
                "val_jja_event_rmse": metrics["event_val_jja"]["full"]["rmse"],
                "val_full_log_rmse": metrics["val"]["full"]["log_rmse"],
                "val_jja_log_rmse": metrics["val"]["jja"]["log_rmse"],
                "val_event_log_rmse": metrics["event_val"]["full"]["log_rmse"],
                "val_jja_event_log_rmse": metrics["event_val_jja"]["full"]["log_rmse"],
                "val_full_wet_fraction_bias": metrics["val"]["full"]["wet_fraction_bias"],
                "val_jja_wet_fraction_bias": metrics["val"]["jja"]["wet_fraction_bias"],
                "val_event_wet_fraction_bias": metrics["event_val"]["full"]["wet_fraction_bias"],
                "val_jja_event_wet_fraction_bias": metrics["event_val_jja"]["full"][
                    "wet_fraction_bias"
                ],
                "val_full_occurrence_f1": metrics["val"]["full"]["occurrence_f1"],
                "val_jja_occurrence_f1": metrics["val"]["jja"]["occurrence_f1"],
                "val_event_occurrence_f1": metrics["event_val"]["full"]["occurrence_f1"],
                "val_jja_event_occurrence_f1": metrics["event_val_jja"]["full"][
                    "occurrence_f1"
                ],
                "val_full_max_rain_bias": metrics["val"]["full"]["max_rain_bias"],
                "val_jja_max_rain_bias": metrics["val"]["jja"]["max_rain_bias"],
                "val_event_max_rain_bias": metrics["event_val"]["full"]["max_rain_bias"],
                "val_jja_event_max_rain_bias": metrics["event_val_jja"]["full"][
                    "max_rain_bias"
                ],
            }
        )
        history.append(row)
        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        save_metric_plot(history, run_dirs["run"] / "metrics.png")
        _save_preview(
            metrics["event_val_jja"],
            run_dirs["run"] / "preview" / f"epoch_{epoch:03d}.npz",
        )

        checkpoint_metrics = {
            "val_full_rmse": metrics["val"]["full"]["rmse"],
            "val_event_rmse": metrics["event_val"]["full"]["rmse"],
            "val_jja_event_rmse": metrics["event_val_jja"]["full"]["rmse"],
        }
        extras = {
            "rain_transform_stats": rain_stats.to_dict(),
            "event_filter": {
                "method": "train_top_fraction_by_rain_mass",
                "top_fraction": float(event_cfg.get("top_fraction", 0.25)),
                "threshold": event_threshold,
            },
        }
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
        improved = False
        if metrics["val"]["full"]["rmse"] < best_full:
            best_full = metrics["val"]["full"]["rmse"]
            save_checkpoint(
                run_dirs["models"] / "best_full1998_rmse.pt",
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
        if metrics["event_val"]["full"]["rmse"] < best_event:
            best_event = metrics["event_val"]["full"]["rmse"]
            save_checkpoint(
                run_dirs["models"] / "best_event_rmse.pt",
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
        if metrics["event_val_jja"]["full"]["rmse"] < best_jja_event:
            best_jja_event = metrics["event_val_jja"]["full"]["rmse"]
            save_checkpoint(
                run_dirs["models"] / "best_jja_event_rmse.pt",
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
            improved = True

        summary = {
            "epoch": epoch,
            "best_full_rmse": best_full,
            "best_event_rmse": best_event,
            "best_jja_event_rmse": best_jja_event,
            "latest": row,
        }
        save_json(run_dirs["run"] / "summary.json", summary)
        print(json.dumps(summary, indent=2))
        if improved:
            bad_epochs = 0
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                break


if __name__ == "__main__":
    main()
