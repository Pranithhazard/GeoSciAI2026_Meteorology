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
from geosciai2026.data.hr_rain_autoencoder import prepare_hr_rain_autoencoder_datasets
from geosciai2026.data.rain_observables import (
    RAIN_OBSERVABLE_NAMES,
    compute_rain_observable_stats,
)
from geosciai2026.data.splits import manifest_to_dict
from geosciai2026.eval.hr_rain_autoencoder import evaluate_hr_rain_autoencoder
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models.hr_rain_beta_vae import HRRainBetaVAE
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metric_plot,
    save_metrics_csv,
)
from geosciai2026.training.engine import count_parameters, make_grad_scaler, move_batch_to_device
from geosciai2026.training.precip_beta_vae_loss import PrecipBetaVAELoss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the HR-rain beta-VAE autoencoder.")
    parser.add_argument("--config", type=str, default="configs/ae_hr_rain_det.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _row_with_defaults(epoch: int) -> dict[str, float | str]:
    row = {
        "epoch": float(epoch),
        "phase": "autoencoder",
        "train_generator_loss": float("nan"),
        "train_critic_loss": float("nan"),
        "train_occurrence_loss": float("nan"),
        "train_amount_loss": float("nan"),
        "train_raw_loss": float("nan"),
        "train_log_loss": float("nan"),
        "train_observable_loss": float("nan"),
        "train_gradient_penalty": float("nan"),
        "train_adversarial_loss": float("nan"),
        "train_kl_loss": float("nan"),
        "train_kl_penalty": float("nan"),
        "train_kl_weight": float("nan"),
        "train_capacity_target": float("nan"),
        "val_full_rmse": float("nan"),
        "val_jja_rmse": float("nan"),
        "val_full_wet_fraction_bias": float("nan"),
        "val_jja_wet_fraction_bias": float("nan"),
        "val_full_occurrence_f1": float("nan"),
        "val_jja_occurrence_f1": float("nan"),
        "val_full_observable_mae": float("nan"),
        "val_jja_observable_mae": float("nan"),
        "val_full_observable_rmse": float("nan"),
        "val_jja_observable_rmse": float("nan"),
    }
    for name in RAIN_OBSERVABLE_NAMES:
        row[f"val_full_obs_{name}_mae"] = float("nan")
        row[f"val_full_obs_{name}_rmse"] = float("nan")
        row[f"val_full_obs_{name}_corr"] = float("nan")
        row[f"val_jja_obs_{name}_mae"] = float("nan")
        row[f"val_jja_obs_{name}_rmse"] = float("nan")
        row[f"val_jja_obs_{name}_corr"] = float("nan")
    return row


def _compute_occurrence_pos_weight(train_dataset, configured: float | None) -> float:
    if configured is not None:
        return float(configured)
    wet_fraction = float(train_dataset.wet_target.float().mean().item())
    wet_fraction = min(max(wet_fraction, 1.0e-6), 1.0 - 1.0e-6)
    return (1.0 - wet_fraction) / wet_fraction


def _save_preview(metrics: dict[str, object], out_path: Path) -> None:
    arrays = metrics["arrays"]
    payload = {
        "rain_recon": arrays["prediction"][:4].astype(np.float32, copy=False),
        "occ_prob": arrays["occurrence_prob"][:4].astype(np.float32, copy=False),
        "amount_raw": arrays["amount_raw"][:4].astype(np.float32, copy=False),
        "target": arrays["target"][:4].astype(np.float32, copy=False),
        "year": arrays["year"][:4],
        "timestep": arrays["timestep"][:4],
    }
    if "observable_prediction" in arrays:
        payload["observable_prediction"] = arrays["observable_prediction"][:4].astype(
            np.float32,
            copy=False,
        )
        payload["observable_target"] = arrays["observable_target"][:4].astype(
            np.float32,
            copy=False,
        )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def _build_model(config: dict[str, object]) -> HRRainBetaVAE:
    model_cfg = config["model"]
    training_cfg = config["training"]
    kl_cfg = training_cfg.get("kl", {})
    latent_hw = tuple(int(v) for v in model_cfg.get("latent_hw", [7, 7]))
    return HRRainBetaVAE(
        in_channels=1,
        hr_topography_channels=1,
        base_channels=int(model_cfg.get("base_channels", 32)),
        latent_channels=int(model_cfg.get("latent_channels", 8)),
        latent_hw=latent_hw,
        dropout=float(model_cfg.get("dropout", 0.1)),
        decoder_use_hr_topography=bool(model_cfg.get("decoder_use_hr_topography", False)),
        amount_log_max=float(model_cfg.get("amount_log_max", 6.0)),
        use_kl=bool(kl_cfg.get("use_kl", False)),
        use_observable_head=bool(model_cfg.get("observable_head", False)),
        observable_dim=int(model_cfg.get("observable_dim", len(RAIN_OBSERVABLE_NAMES))),
        observable_hidden_dim=int(model_cfg.get("observable_hidden_dim", 128)),
    )


def _mean_observable_metric(
    metrics: dict[str, object],
    split_key: str,
    metric_name: str,
) -> float:
    obs_metrics = metrics.get(split_key)
    if not obs_metrics:
        return float("nan")
    values = [float(item[metric_name]) for item in obs_metrics.values()]
    return float(np.mean(values)) if values else float("nan")


def _fill_observable_rows(row: dict[str, float | str], val_metrics: dict[str, object]) -> None:
    row["val_full_observable_mae"] = _mean_observable_metric(
        val_metrics,
        "observables_full",
        "mae",
    )
    row["val_jja_observable_mae"] = _mean_observable_metric(
        val_metrics,
        "observables_jja",
        "mae",
    )
    row["val_full_observable_rmse"] = _mean_observable_metric(
        val_metrics,
        "observables_full",
        "rmse",
    )
    row["val_jja_observable_rmse"] = _mean_observable_metric(
        val_metrics,
        "observables_jja",
        "rmse",
    )
    for split_name, prefix in (("observables_full", "val_full"), ("observables_jja", "val_jja")):
        obs_metrics = val_metrics.get(split_name, {})
        for name in RAIN_OBSERVABLE_NAMES:
            if name not in obs_metrics:
                continue
            row[f"{prefix}_obs_{name}_mae"] = float(obs_metrics[name]["mae"])
            row[f"{prefix}_obs_{name}_rmse"] = float(obs_metrics[name]["rmse"])
            row[f"{prefix}_obs_{name}_corr"] = float(obs_metrics[name]["corr"])


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device

    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:1"))
    amp_enabled = bool(config.get("amp", False))
    run_dirs = resolve_run_dirs(config, root=ROOT)

    _, manifests, stats, datasets = prepare_hr_rain_autoencoder_datasets(config, root=ROOT)
    train_dataset = datasets["train"]
    val_dataset = datasets["val"]

    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    batch_size = int(training_cfg.get("batch_size", 32))
    val_batch_size = int(validation_cfg.get("batch_size", batch_size))

    occurrence_pos_weight = _compute_occurrence_pos_weight(
        train_dataset,
        training_cfg.get("occurrence_pos_weight"),
    )
    config.setdefault("training", {})["occurrence_pos_weight"] = occurrence_pos_weight
    observable_stats = compute_rain_observable_stats(
        train_dataset.x_hr_rain,
        wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
        dry_mass_threshold=float(config.get("data", {}).get("dry_mass_threshold", 1.0e-6)),
    )

    save_config_copy(config, run_dirs["run"] / "config.yaml")
    save_json(run_dirs["run"] / "normalization_stats.json", stats.to_dict())
    save_json(run_dirs["run"] / "observable_stats.json", observable_stats.to_dict())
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

    model = _build_model(config).to(device)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(training_cfg.get("learning_rate", 1.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    scaler = make_grad_scaler(device, amp_enabled)
    kl_cfg = training_cfg.get("kl", {})
    loss_fn = PrecipBetaVAELoss(
        occurrence_positive_weight=occurrence_pos_weight,
        loss_weights=training_cfg.get(
            "loss_weights",
            {"occurrence": 4.0, "amount": 2.0, "raw": 100.0, "log": 10.0},
        ),
        use_kl=bool(kl_cfg.get("use_kl", False)),
        kl_mode=str(kl_cfg.get("mode", "beta")),
        beta=float(kl_cfg.get("beta", 1.0e-4)),
        beta_warmup_epochs=int(kl_cfg.get("beta_warmup_epochs", 0)),
        capacity_max=float(kl_cfg.get("capacity_max", 25.0)),
        capacity_warmup_epochs=int(kl_cfg.get("capacity_warmup_epochs", 20)),
        capacity_gamma=float(kl_cfg.get("capacity_gamma", 25.0)),
        occurrence_loss_type=str(training_cfg.get("occurrence_loss", "bce")),
        focal_gamma=float(training_cfg.get("focal_gamma", 2.0)),
        amount_loss_type=str(training_cfg.get("amount_loss", "huber")),
        observable_stats=observable_stats,
        observable_loss_weight=float(training_cfg.get("observable_loss_weight", 0.0)),
        observable_loss_type=str(training_cfg.get("observable_loss", "smooth_l1")),
    )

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
        "occurrence_pos_weight": occurrence_pos_weight,
        "device": str(device),
    }
    save_json(run_dirs["run"] / "model_summary.json", model_summary)
    print(json.dumps(model_summary, indent=2))

    epochs = int(training_cfg.get("epochs", 60))
    gradient_clip_norm = training_cfg.get("gradient_clip_norm")
    gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)
    bad_epochs = 0
    patience = training_cfg.get("early_stop_patience")
    patience = None if patience is None else int(patience)

    for epoch in range(start_epoch, epochs):
        model.train()
        totals = {
            "total_loss": 0.0,
            "occurrence_loss": 0.0,
            "amount_loss": 0.0,
            "raw_loss": 0.0,
            "log_loss": 0.0,
            "observable_loss": 0.0,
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
                output = model(batch["x_hr_rain"], batch["z_hr"])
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

        row = _row_with_defaults(epoch)
        row["train_generator_loss"] = totals["total_loss"] / max(batch_count, 1)
        row["train_occurrence_loss"] = totals["occurrence_loss"] / max(batch_count, 1)
        row["train_amount_loss"] = totals["amount_loss"] / max(batch_count, 1)
        row["train_raw_loss"] = totals["raw_loss"] / max(batch_count, 1)
        row["train_log_loss"] = totals["log_loss"] / max(batch_count, 1)
        row["train_observable_loss"] = totals["observable_loss"] / max(batch_count, 1)
        row["train_kl_loss"] = totals["kl_loss"] / max(batch_count, 1)
        row["train_kl_penalty"] = totals["kl_penalty"] / max(batch_count, 1)
        row["train_kl_weight"] = totals["kl_weight"] / max(batch_count, 1)
        row["train_capacity_target"] = totals["capacity_target"] / max(batch_count, 1)

        val_metrics = evaluate_hr_rain_autoencoder(
            model,
            val_loader,
            device=device,
            amp_enabled=amp_enabled,
            wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
            jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
            observable_stats=observable_stats if model.use_observable_head else None,
        )
        row["val_full_rmse"] = val_metrics["full"]["rmse"]
        row["val_jja_rmse"] = val_metrics["jja"]["rmse"]
        row["val_full_wet_fraction_bias"] = val_metrics["full"]["wet_fraction_bias"]
        row["val_jja_wet_fraction_bias"] = val_metrics["jja"]["wet_fraction_bias"]
        row["val_full_occurrence_f1"] = val_metrics["full"]["occurrence_f1"]
        row["val_jja_occurrence_f1"] = val_metrics["jja"]["occurrence_f1"]
        _fill_observable_rows(row, val_metrics)
        history.append(row)
        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        save_metric_plot(history, run_dirs["run"] / "metrics.png")

        checkpoint_metrics = {
            "phase": row["phase"],
            "val_full_rmse": row["val_full_rmse"],
            "val_jja_rmse": row["val_jja_rmse"],
            "val_full_wet_fraction_bias": row["val_full_wet_fraction_bias"],
            "val_jja_wet_fraction_bias": row["val_jja_wet_fraction_bias"],
            "val_full_occurrence_f1": row["val_full_occurrence_f1"],
            "val_jja_occurrence_f1": row["val_jja_occurrence_f1"],
            "val_full_observable_mae": row["val_full_observable_mae"],
            "val_jja_observable_mae": row["val_jja_observable_mae"],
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
            normalization_stats=stats.to_dict(),
            extras={"observable_stats": observable_stats.to_dict()},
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
                extras={"observable_stats": observable_stats.to_dict()},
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
                extras={"observable_stats": observable_stats.to_dict()},
            )
            _save_preview(val_metrics, run_dirs["run"] / "best_jja_preview.npz")
        else:
            bad_epochs += 1

        summary = {
            "epoch": epoch,
            "best_full_rmse": best_full_rmse,
            "best_jja_rmse": best_jja_rmse,
        }
        save_json(run_dirs["run"] / "summary.json", summary)
        print(json.dumps(row, indent=2))

        if patience is not None and bad_epochs >= patience:
            print(
                json.dumps(
                    {
                        "message": "Early stopping triggered",
                        "epoch": epoch,
                        "bad_epochs": bad_epochs,
                        "patience": patience,
                    },
                    indent=2,
                )
            )
            break


if __name__ == "__main__":
    main()
