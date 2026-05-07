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
from geosciai2026.data.lr_meteorology_autoencoder import (
    DEFAULT_LR_MET_DYNAMIC_VARS,
    prepare_lr_meteorology_autoencoder_datasets,
    validate_lr_met_dynamic_vars,
)
from geosciai2026.data.splits import manifest_to_dict
from geosciai2026.eval.lr_meteorology_autoencoder import evaluate_lr_meteorology_autoencoder
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.lr_meteorology_beta_vae import LRMeteorologyBetaVAE
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metric_plot,
    save_metrics_csv,
)
from geosciai2026.training.engine import count_parameters, make_grad_scaler, move_batch_to_device
from geosciai2026.training.lr_meteorology_vae_loss import LRMeteorologyVAELoss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LR-meteorology beta-VAE autoencoder.")
    parser.add_argument("--config", type=str, default="configs/lrmet_vae_sp10_beta1em2.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _dynamic_vars(config: dict[str, object]) -> tuple[str, ...]:
    return validate_lr_met_dynamic_vars(
        config.get("data", {}).get("dynamic_vars", DEFAULT_LR_MET_DYNAMIC_VARS)
    )


def _build_model(config: dict[str, object], *, in_channels: int) -> LRMeteorologyBetaVAE:
    model_cfg = config["model"]
    training_cfg = config["training"]
    kl_cfg = training_cfg.get("kl", {})
    latent_hw = tuple(int(v) for v in model_cfg.get("latent_hw", [10, 10]))
    return LRMeteorologyBetaVAE(
        in_channels=in_channels,
        out_channels=in_channels,
        lr_topography_channels=1,
        base_channels=int(model_cfg.get("base_channels", 32)),
        latent_channels=int(model_cfg.get("latent_channels", 1)),
        latent_hw=latent_hw,
        dropout=float(model_cfg.get("dropout", 0.1)),
        decoder_use_lr_topography=bool(model_cfg.get("decoder_use_lr_topography", True)),
        use_kl=bool(kl_cfg.get("use_kl", True)),
    )


def _build_loss(config: dict[str, object]) -> LRMeteorologyVAELoss:
    training_cfg = config["training"]
    kl_cfg = training_cfg.get("kl", {})
    return LRMeteorologyVAELoss(
        reconstruction_loss=str(training_cfg.get("reconstruction_loss", "smooth_l1")),
        reconstruction_weight=float(training_cfg.get("reconstruction_weight", 1.0)),
        use_kl=bool(kl_cfg.get("use_kl", True)),
        kl_mode=str(kl_cfg.get("mode", "beta")),
        beta=float(kl_cfg.get("beta", 1.0e-2)),
        beta_warmup_epochs=int(kl_cfg.get("beta_warmup_epochs", 20)),
        capacity_max=float(kl_cfg.get("capacity_max", 25.0)),
        capacity_warmup_epochs=int(kl_cfg.get("capacity_warmup_epochs", 20)),
        capacity_gamma=float(kl_cfg.get("capacity_gamma", 25.0)),
    )


def _row_with_defaults(epoch: int, dynamic_vars: tuple[str, ...]) -> dict[str, float | str]:
    row: dict[str, float | str] = {
        "epoch": float(epoch),
        "phase": "lr_meteorology_vae",
        "train_generator_loss": float("nan"),
        "train_critic_loss": float("nan"),
        "train_reconstruction_loss": float("nan"),
        "train_mse_loss": float("nan"),
        "train_kl_loss": float("nan"),
        "train_kl_penalty": float("nan"),
        "train_kl_weight": float("nan"),
        "train_capacity_target": float("nan"),
        "val_full_rmse": float("nan"),
        "val_jja_rmse": float("nan"),
        "val_full_mae": float("nan"),
        "val_jja_mae": float("nan"),
        "val_full_corr": float("nan"),
        "val_jja_corr": float("nan"),
        "val_latent_kl_mean": float("nan"),
        "val_latent_kl_std": float("nan"),
        "val_latent_posterior_std_mean": float("nan"),
        "val_latent_mu_mean": float("nan"),
        "val_latent_mu_std": float("nan"),
    }
    for name in dynamic_vars:
        row[f"val_full_{name}_rmse"] = float("nan")
        row[f"val_full_{name}_mae"] = float("nan")
        row[f"val_full_{name}_corr"] = float("nan")
        row[f"val_jja_{name}_rmse"] = float("nan")
        row[f"val_jja_{name}_mae"] = float("nan")
        row[f"val_jja_{name}_corr"] = float("nan")
    return row


def _fill_eval_rows(row: dict[str, float | str], metrics: dict[str, object]) -> None:
    for split_name, prefix in (("full", "val_full"), ("jja", "val_jja")):
        split_metrics = metrics[split_name]
        row[f"{prefix}_rmse"] = float(split_metrics["rmse"])
        row[f"{prefix}_mae"] = float(split_metrics["mae"])
        row[f"{prefix}_corr"] = float(split_metrics["corr"])
        per_variable = split_metrics["per_variable"]
        for name, var_metrics in per_variable.items():
            row[f"{prefix}_{name}_rmse"] = float(var_metrics["rmse"])
            row[f"{prefix}_{name}_mae"] = float(var_metrics["mae"])
            row[f"{prefix}_{name}_corr"] = float(var_metrics["corr"])
    latent = metrics["latent"]
    row["val_latent_kl_mean"] = float(latent["kl_mean"])
    row["val_latent_kl_std"] = float(latent["kl_std"])
    row["val_latent_posterior_std_mean"] = float(latent["posterior_std_mean"])
    row["val_latent_mu_mean"] = float(latent["mu_mean"])
    row["val_latent_mu_std"] = float(latent["mu_std"])


def _save_preview(metrics: dict[str, object], out_path: Path) -> None:
    arrays = metrics["arrays"]
    payload = {
        "prediction": arrays["prediction"][:8].astype(np.float32, copy=False),
        "target": arrays["target"][:8].astype(np.float32, copy=False),
        "mu": arrays["mu"][:8].astype(np.float32, copy=False),
        "logvar": arrays["logvar"][:8].astype(np.float32, copy=False),
        "year": arrays["year"][:8],
        "timestep": arrays["timestep"][:8],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device

    dynamic_vars = _dynamic_vars(config)
    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:0"))
    amp_enabled = bool(config.get("amp", False))
    run_dirs = resolve_run_dirs(config, root=ROOT)

    _, manifests, stats, datasets = prepare_lr_meteorology_autoencoder_datasets(config, root=ROOT)
    train_dataset = datasets["train"]
    val_dataset = datasets["val"]

    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    batch_size = int(training_cfg.get("batch_size", 32))
    val_batch_size = int(validation_cfg.get("batch_size", batch_size))

    config.setdefault("data", {})["dynamic_vars"] = list(dynamic_vars)
    save_config_copy(config, run_dirs["run"] / "config.yaml")
    save_json(run_dirs["run"] / "normalization_stats.json", stats.to_dict())
    save_json(
        run_dirs["run"] / "split_manifest.json",
        {name: manifest_to_dict(refs) for name, refs in manifests.items() if name != "hidden_eval"},
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        pin_memory=bool(config["dataloader"].get("pin_memory", True)),
    )

    model = _build_model(config, in_channels=len(dynamic_vars)).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 1.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    scaler = make_grad_scaler(device, amp_enabled)
    loss_fn = _build_loss(config)

    start_epoch = 0
    best_full_rmse = float("inf")
    best_jja_rmse = float("inf")
    history: list[dict[str, float | str]] = []

    if args.resume:
        checkpoint = load_checkpoint(
            args.resume,
            generator=model,
            optimizer_g=optimizer,
            map_location=device,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        saved_metrics = checkpoint.get("metrics", {})
        best_full_rmse = float(saved_metrics.get("val_full_rmse", best_full_rmse))
        best_jja_rmse = float(saved_metrics.get("val_jja_rmse", best_jja_rmse))

    model_summary = {
        "model_parameters": count_parameters(model),
        "dynamic_vars": list(dynamic_vars),
        "device": str(device),
    }
    save_json(run_dirs["run"] / "model_summary.json", model_summary)
    print(json.dumps(model_summary, indent=2))

    epochs = int(training_cfg.get("epochs", 150))
    gradient_clip_norm = training_cfg.get("gradient_clip_norm")
    gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)
    bad_epochs = 0
    patience = training_cfg.get("early_stop_patience")
    patience = None if patience is None else int(patience)

    for epoch in range(start_epoch, epochs):
        model.train()
        totals = {
            "total_loss": 0.0,
            "reconstruction_loss": 0.0,
            "mse_loss": 0.0,
            "kl_loss": 0.0,
            "kl_penalty": 0.0,
            "kl_weight": 0.0,
            "capacity_target": 0.0,
        }
        batch_count = 0
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=bool(amp_enabled and device.type == "cuda"),
            ):
                output = model(batch["x_lr_met"], batch["z_lr"])
                losses = loss_fn(output, batch, epoch=epoch)
                total_loss = losses["total_loss"]

            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
                if gradient_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    clip_grad_norm_(model.parameters(), gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                if gradient_clip_norm is not None:
                    clip_grad_norm_(model.parameters(), gradient_clip_norm)
                optimizer.step()

            for key in totals:
                totals[key] += float(losses[key].detach().item())
            batch_count += 1

        row = _row_with_defaults(epoch, dynamic_vars)
        row["train_generator_loss"] = totals["total_loss"] / max(batch_count, 1)
        row["train_reconstruction_loss"] = totals["reconstruction_loss"] / max(batch_count, 1)
        row["train_mse_loss"] = totals["mse_loss"] / max(batch_count, 1)
        row["train_kl_loss"] = totals["kl_loss"] / max(batch_count, 1)
        row["train_kl_penalty"] = totals["kl_penalty"] / max(batch_count, 1)
        row["train_kl_weight"] = totals["kl_weight"] / max(batch_count, 1)
        row["train_capacity_target"] = totals["capacity_target"] / max(batch_count, 1)

        val_metrics = evaluate_lr_meteorology_autoencoder(
            model,
            val_loader,
            device=device,
            amp_enabled=amp_enabled,
            jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
            dynamic_vars=dynamic_vars,
        )
        _fill_eval_rows(row, val_metrics)
        history.append(row)
        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        save_metric_plot(history, run_dirs["run"] / "metrics.png")

        checkpoint_metrics = {
            "phase": row["phase"],
            "val_full_rmse": row["val_full_rmse"],
            "val_jja_rmse": row["val_jja_rmse"],
            "val_full_mae": row["val_full_mae"],
            "val_jja_mae": row["val_jja_mae"],
            "val_latent_kl_mean": row["val_latent_kl_mean"],
            "val_latent_posterior_std_mean": row["val_latent_posterior_std_mean"],
        }
        checkpoint_extras = {"dynamic_vars": list(dynamic_vars)}
        save_checkpoint(
            run_dirs["models"] / "last.pt",
            generator=model,
            critic=None,
            optimizer_g=optimizer,
            optimizer_c=None,
            epoch=epoch,
            metrics=checkpoint_metrics,
            config=config,
            normalization_stats=stats.to_dict(),
            extras=checkpoint_extras,
        )

        if row["val_full_rmse"] < best_full_rmse:
            best_full_rmse = row["val_full_rmse"]
            save_checkpoint(
                run_dirs["models"] / "best_full1998_rmse.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats=stats.to_dict(),
                extras=checkpoint_extras,
            )

        if row["val_jja_rmse"] < best_jja_rmse:
            best_jja_rmse = row["val_jja_rmse"]
            bad_epochs = 0
            save_checkpoint(
                run_dirs["models"] / "best_jja_rmse.pt",
                generator=model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats=stats.to_dict(),
                extras=checkpoint_extras,
            )
            _save_preview(val_metrics, run_dirs["run"] / "preview_best_jja.npz")
        else:
            bad_epochs += 1

        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "train_loss": row["train_generator_loss"],
                    "val_full_rmse": row["val_full_rmse"],
                    "val_jja_rmse": row["val_jja_rmse"],
                    "bad_epochs": bad_epochs,
                },
                indent=2,
            )
        )
        if patience is not None and bad_epochs >= patience:
            print(f"Early stopping triggered after {bad_epochs} epochs without JJA improvement.")
            break

    save_json(
        run_dirs["run"] / "summary.json",
        {
            "best_full_rmse": best_full_rmse,
            "best_jja_rmse": best_jja_rmse,
            "epochs_completed": len(history),
            "dynamic_vars": list(dynamic_vars),
        },
    )


if __name__ == "__main__":
    main()
