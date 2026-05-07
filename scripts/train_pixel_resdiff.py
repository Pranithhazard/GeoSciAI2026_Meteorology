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
    PixelResidualDataset,
    RainTransformStats,
    manifest_to_dict,
    prepare_pixel_diffusion_datasets,
)
from geosciai2026.eval.pixel_diffusion import evaluate_pixel_resdiff, residual_target_from_batch
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models import PixelResidualDiffusionModel
from geosciai2026.training import count_parameters
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metric_plot,
    save_metrics_csv,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train pixel-space residual diffusion.")
    parser.add_argument("--config", type=str, default="configs/pixel_resdiff_v1.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _lr_channels(config: dict[str, object]) -> int:
    if bool(config["model"].get("use_lr_rain", True)):
        return len(LR_CHANNEL_ORDER)
    return len(LR_CHANNEL_ORDER_NO_RAIN)


def _resolve_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def _load_rain_stats(cache_dir: Path) -> RainTransformStats:
    stats_path = cache_dir / "rain_transform_stats.json"
    if not stats_path.exists():
        raise FileNotFoundError(
            f"Missing residual stats file: {stats_path}. Run cache_pixel_base_predictions.py first."
        )
    with stats_path.open("r", encoding="utf-8") as handle:
        return RainTransformStats.from_dict(json.load(handle))


def _build_model(config: dict[str, object]) -> PixelResidualDiffusionModel:
    model_cfg = config["model"]
    diffusion_cfg = config["diffusion"]
    return PixelResidualDiffusionModel(
        lr_channels=_lr_channels(config),
        temporal_window=int(model_cfg.get("temporal_window", 8)),
        base_channels=int(model_cfg.get("base_channels", 48)),
        time_embed_dim=int(model_cfg.get("time_embed_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.05)),
        diffusion_num_train_timesteps=int(diffusion_cfg.get("num_train_timesteps", 1000)),
        diffusion_beta_schedule=str(diffusion_cfg.get("beta_schedule", "cosine")),
        diffusion_linear_start=float(diffusion_cfg.get("linear_start", 1.0e-4)),
        diffusion_linear_end=float(diffusion_cfg.get("linear_end", 2.0e-2)),
        ddim_eta=float(diffusion_cfg.get("eta", 0.0)),
        sample_residual_clip=model_cfg.get("sample_residual_clip", 20.0),
    )


def _row(epoch: int) -> dict[str, float | str]:
    return {
        "epoch": float(epoch),
        "phase": "pixel_resdiff",
        "train_generator_loss": float("nan"),
        "train_diffusion_loss": float("nan"),
        "val_full_rmse": float("nan"),
        "val_jja_rmse": float("nan"),
        "val_full_log_rmse": float("nan"),
        "val_jja_log_rmse": float("nan"),
        "val_full_wet_fraction_bias": float("nan"),
        "val_jja_wet_fraction_bias": float("nan"),
        "val_full_occurrence_f1": float("nan"),
        "val_jja_occurrence_f1": float("nan"),
        "val_full_max_rain_bias": float("nan"),
        "val_jja_max_rain_bias": float("nan"),
        "val_full_base_rmse": float("nan"),
        "val_jja_base_rmse": float("nan"),
        "val_full_ensemble_rmse": float("nan"),
        "val_jja_ensemble_rmse": float("nan"),
    }


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _save_preview(metrics: dict[str, object], out_path: Path) -> None:
    arrays = metrics["arrays"]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        sample_prediction=arrays["sample_prediction"][:4].astype(np.float32, copy=False),
        ensemble_prediction=arrays["ensemble_prediction"][:4].astype(np.float32, copy=False),
        base_prediction=arrays["base_prediction"][:4].astype(np.float32, copy=False),
        target=arrays["target"][:4].astype(np.float32, copy=False),
        residual_sample=arrays["residual_sample"][:4].astype(np.float32, copy=False),
        year=arrays["year"][:4],
        timestep=arrays["timestep"][:4],
    )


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
    cache_dir = _resolve_path(config["base"]["cache_dir"])
    rain_stats = _load_rain_stats(cache_dir)
    residual_datasets = {
        split: PixelResidualDataset(datasets[split], cache_dir / f"{split}.npz")
        for split in ("train", "val", "val_jja")
    }

    save_config_copy(config, run_dirs["run"] / "config.yaml")
    save_json(run_dirs["run"] / "normalization_stats.json", norm_stats.to_dict())
    save_json(run_dirs["run"] / "rain_transform_stats.json", rain_stats.to_dict())
    save_json(
        run_dirs["run"] / "split_manifest.json",
        {name: manifest_to_dict(refs) for name, refs in manifests.items()},
    )

    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    dataloader_cfg = config.get("dataloader", {})
    batch_size = int(training_cfg.get("batch_size", 16))
    val_batch_size = int(validation_cfg.get("batch_size", batch_size))
    train_loader = DataLoader(
        residual_datasets["train"],
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(dataloader_cfg.get("num_workers", 0)),
        pin_memory=bool(dataloader_cfg.get("pin_memory", True)),
    )
    val_loader = DataLoader(
        residual_datasets["val"],
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=int(dataloader_cfg.get("num_workers", 0)),
        pin_memory=bool(dataloader_cfg.get("pin_memory", True)),
    )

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
        "base_cache_dir": str(cache_dir),
        "rain_transform_stats": rain_stats.to_dict(),
    }
    save_json(run_dirs["run"] / "model_summary.json", model_summary)
    print(json.dumps(model_summary, indent=2))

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

    epochs = int(training_cfg.get("epochs", 100))
    patience = training_cfg.get("early_stop_patience")
    patience = None if patience is None else int(patience)
    bad_epochs = 0
    grad_clip = training_cfg.get("gradient_clip_norm")
    grad_clip = None if grad_clip is None else float(grad_clip)
    diffusion_steps = int(model.schedule.num_train_timesteps)
    validation_sampler = str(
        validation_cfg.get("sampler", config["diffusion"].get("sampler", "ddim"))
    )
    validation_sampling_steps = int(
        validation_cfg.get("sampling_steps", config["diffusion"].get("sampling_steps", 50))
    )
    validation_seed = validation_cfg.get("sample_seed", 123)
    validation_seed = None if validation_seed is None else int(validation_seed)
    validation_num_samples = int(validation_cfg.get("num_samples", 1))
    eps_weight = float(training_cfg.get("loss_weights", {}).get("eps", 1.0))

    for epoch in range(start_epoch, epochs):
        model.train()
        total_loss = 0.0
        batches = 0
        for batch in train_loader:
            batch = _move_batch(batch, device)
            residual_target = residual_target_from_batch(batch, rain_stats)
            noise = torch.randn_like(residual_target)
            timesteps = torch.randint(0, diffusion_steps, (residual_target.size(0),), device=device)
            residual_t = model.schedule.q_sample(residual_target, timesteps, noise)
            optimizer.zero_grad(set_to_none=True)
            with _autocast_context(device, amp_enabled):
                eps_hat = model(
                    residual_t,
                    timesteps,
                    x_lr=batch["x_lr"],
                    z_hr=batch["z_hr"],
                    base_s=batch["base_s"],
                )["eps_hat"]
                loss = F.mse_loss(eps_hat, noise) * eps_weight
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

        metrics = evaluate_pixel_resdiff(
            model,
            val_loader,
            device=device,
            stats=rain_stats,
            wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
            sampler=validation_sampler,
            sampling_steps=validation_sampling_steps,
            num_samples=validation_num_samples,
            sampling_seed=validation_seed,
            residual_scale=float(validation_cfg.get("residual_scale", 1.0)),
            jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
        )
        row = _row(epoch)
        row.update(
            {
                "train_generator_loss": total_loss / max(batches, 1),
                "train_diffusion_loss": total_loss / max(batches, 1),
                "val_full_rmse": metrics["full"]["rmse"],
                "val_jja_rmse": metrics["jja"]["rmse"],
                "val_full_log_rmse": metrics["full"]["log_rmse"],
                "val_jja_log_rmse": metrics["jja"]["log_rmse"],
                "val_full_wet_fraction_bias": metrics["full"]["wet_fraction_bias"],
                "val_jja_wet_fraction_bias": metrics["jja"]["wet_fraction_bias"],
                "val_full_occurrence_f1": metrics["full"]["occurrence_f1"],
                "val_jja_occurrence_f1": metrics["jja"]["occurrence_f1"],
                "val_full_max_rain_bias": metrics["full"]["max_rain_bias"],
                "val_jja_max_rain_bias": metrics["jja"]["max_rain_bias"],
                "val_full_base_rmse": metrics["base_full"]["rmse"],
                "val_jja_base_rmse": metrics["base_jja"]["rmse"],
                "val_full_ensemble_rmse": metrics["ensemble_full"]["rmse"],
                "val_jja_ensemble_rmse": metrics["ensemble_jja"]["rmse"],
            }
        )
        history.append(row)
        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        save_metric_plot(history, run_dirs["run"] / "metrics.png")
        _save_preview(metrics, run_dirs["run"] / "preview" / f"epoch_{epoch:03d}.npz")

        checkpoint_metrics = {
            "val_full_rmse": metrics["full"]["rmse"],
            "val_jja_rmse": metrics["jja"]["rmse"],
            "val_full_base_rmse": metrics["base_full"]["rmse"],
            "val_jja_base_rmse": metrics["base_jja"]["rmse"],
        }
        extras = {"rain_transform_stats": rain_stats.to_dict(), "base_cache_dir": str(cache_dir)}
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
        if metrics["full"]["rmse"] < best_full:
            best_full = metrics["full"]["rmse"]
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
            improved = True
        if metrics["jja"]["rmse"] < best_jja:
            best_jja = metrics["jja"]["rmse"]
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
            improved = True
        summary = {
            "epoch": epoch,
            "best_full_rmse": best_full,
            "best_jja_rmse": best_jja,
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
