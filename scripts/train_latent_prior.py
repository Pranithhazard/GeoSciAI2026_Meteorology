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
from geosciai2026.data import LR_CHANNEL_ORDER, LR_CHANNEL_ORDER_NO_RAIN, manifest_to_dict
from geosciai2026.data.latent_prior import prepare_latent_prior_datasets
from geosciai2026.eval.latent_prior import evaluate_latent_prior
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models import DeterministicLatentRegressor, GaussianLatentPriorNet
from geosciai2026.models.latent_prior_net import load_frozen_stage1_backbone
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metric_plot,
    save_metrics_csv,
)
from geosciai2026.training.engine import count_parameters, make_grad_scaler, move_batch_to_device
from geosciai2026.training.latent_prior_loss import LatentPriorLoss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the frozen-backbone latent prior.")
    parser.add_argument("--config", type=str, default="configs/stage2_latent_regressor_a2.yaml")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def _row_with_defaults(epoch: int, *, phase: str) -> dict[str, float | str]:
    return {
        "epoch": float(epoch),
        "phase": phase,
        "train_generator_loss": float("nan"),
        "train_critic_loss": float("nan"),
        "train_latent_loss": float("nan"),
        "train_latent_kl_loss": float("nan"),
        "train_latent_mean_loss": float("nan"),
        "train_occurrence_loss": float("nan"),
        "train_amount_loss": float("nan"),
        "train_raw_loss": float("nan"),
        "train_log_loss": float("nan"),
        "train_gradient_penalty": float("nan"),
        "train_adversarial_loss": float("nan"),
        "val_full_rmse": float("nan"),
        "val_jja_rmse": float("nan"),
        "val_full_wet_fraction_bias": float("nan"),
        "val_jja_wet_fraction_bias": float("nan"),
        "val_full_occurrence_f1": float("nan"),
        "val_jja_occurrence_f1": float("nan"),
        "val_full_latent_mean_error": float("nan"),
        "val_jja_latent_mean_error": float("nan"),
    }


def _lr_channels(config: dict[str, object]) -> int:
    if bool(config["model"].get("use_lr_rain", False)):
        return len(LR_CHANNEL_ORDER)
    return len(LR_CHANNEL_ORDER_NO_RAIN)


def _compute_occurrence_pos_weight(train_dataset, configured: float | None) -> float:
    if configured is not None:
        return float(configured)
    wet_fraction = float(train_dataset.wet_target.float().mean().item())
    wet_fraction = min(max(wet_fraction, 1.0e-6), 1.0 - 1.0e-6)
    return (1.0 - wet_fraction) / wet_fraction


def _save_preview(metrics: dict[str, object], out_path: Path) -> None:
    arrays = metrics["arrays"]
    payload = {
        "posterior_prediction": arrays["posterior_prediction"][:4].astype(np.float32, copy=False),
        "prior_prediction": arrays["prior_prediction"][:4].astype(np.float32, copy=False),
        "target": arrays["target"][:4].astype(np.float32, copy=False),
        "latent_target": arrays["latent_target"][:4].astype(np.float32, copy=False),
        "latent_prediction": arrays["latent_prediction"][:4].astype(np.float32, copy=False),
        "year": arrays["year"][:4],
        "timestep": arrays["timestep"][:4],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def _build_prior_model(
    config: dict[str, object], *, latent_channels: int, latent_hw: tuple[int, int]
):
    model_cfg = config["model"]
    common_kwargs = dict(
        lr_channels=_lr_channels(config),
        prior_use_hr_topography=bool(model_cfg.get("prior_use_hr_topography", False)),
        hr_topography_channels=1,
        temporal_window=int(model_cfg.get("temporal_window", 8)),
        temporal_compression=str(model_cfg.get("temporal_compression", "average")),
        base_channels=int(model_cfg.get("base_channels", 32)),
        recurrent_channels=tuple(int(x) for x in model_cfg.get("recurrent_channels", [32, 64, 64])),
        latent_channels=latent_channels,
        latent_hw=latent_hw,
        latent_feature_channels=int(model_cfg.get("latent_feature_channels", 32)),
        dropout=float(model_cfg.get("dropout", 0.15)),
        recurrent_dropout=float(model_cfg.get("recurrent_dropout", 0.0)),
    )
    prior_variant = str(model_cfg.get("prior_variant", "deterministic"))
    if prior_variant == "deterministic":
        return DeterministicLatentRegressor(**common_kwargs), prior_variant
    if prior_variant == "gaussian":
        return GaussianLatentPriorNet(**common_kwargs), prior_variant
    raise ValueError(f"Unsupported prior_variant: {prior_variant}")


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device

    set_seed(int(config.get("seed", 42)))
    device = resolve_device(config.get("device", "cuda:1"))
    amp_enabled = bool(config.get("amp", False))
    run_dirs = resolve_run_dirs(config, root=ROOT)

    _, manifests, stats, datasets = prepare_latent_prior_datasets(config, root=ROOT)
    train_dataset = datasets["train"]
    val_dataset = datasets["val"]

    training_cfg = config["training"]
    validation_cfg = config.get("validation", {})
    batch_size = int(training_cfg.get("batch_size", 16))
    val_batch_size = int(validation_cfg.get("batch_size", batch_size))

    occurrence_pos_weight = _compute_occurrence_pos_weight(
        train_dataset,
        training_cfg.get("occurrence_pos_weight"),
    )
    config.setdefault("training", {})["occurrence_pos_weight"] = occurrence_pos_weight

    save_config_copy(config, run_dirs["run"] / "config.yaml")
    save_json(run_dirs["run"] / "normalization_stats.json", stats.to_dict())
    save_json(
        run_dirs["run"] / "split_manifest.json",
        {name: manifest_to_dict(refs) for name, refs in manifests.items()},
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

    frozen_backbone, stage1_config, stage1_checkpoint = load_frozen_stage1_backbone(
        config,
        root=ROOT,
        device=device,
    )
    prior_model, prior_variant = _build_prior_model(
        config,
        latent_channels=frozen_backbone.latent_channels,
        latent_hw=frozen_backbone.latent_hw,
    )
    prior_model = prior_model.to(device)

    optimizer = optim.AdamW(
        prior_model.parameters(),
        lr=float(training_cfg.get("learning_rate", 1.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    scaler = make_grad_scaler(device, amp_enabled)
    loss_fn = LatentPriorLoss(
        prior_variant=prior_variant,
        occurrence_positive_weight=occurrence_pos_weight,
        loss_weights=training_cfg.get(
            "loss_weights",
            {
                "latent": 10.0,
                "latent_kl": 1.0,
                "latent_mean": 5.0,
                "occurrence": 4.0,
                "amount": 2.0,
                "raw": 100.0,
                "log": 10.0,
            },
        ),
        latent_loss_type=str(training_cfg.get("latent_loss", "huber")),
        amount_loss_type=str(training_cfg.get("amount_loss", "huber")),
        field_loss_type=str(training_cfg.get("field_loss", "mse")),
    )

    start_epoch = 0
    best_full_rmse = float("inf")
    best_jja_rmse = float("inf")
    history: list[dict[str, float | str]] = []

    if args.resume:
        checkpoint = load_checkpoint(
            args.resume,
            generator=prior_model,
            optimizer_g=optimizer,
            map_location=device,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        saved_metrics = checkpoint.get("metrics", {})
        best_full_rmse = float(saved_metrics.get("val_full_rmse", best_full_rmse))
        best_jja_rmse = float(saved_metrics.get("val_jja_rmse", best_jja_rmse))

    model_summary = {
        "model_parameters": count_parameters(prior_model),
        "occurrence_pos_weight": occurrence_pos_weight,
        "device": str(device),
        "prior_variant": prior_variant,
        "stage1_backbone_run": stage1_config.get("run_name"),
        "stage1_backbone_checkpoint_epoch": stage1_checkpoint.get("epoch"),
        "decoder_use_hr_topography": frozen_backbone.decoder_use_hr_topography,
        "prior_use_hr_topography": bool(config["model"].get("prior_use_hr_topography", False)),
    }
    save_json(run_dirs["run"] / "model_summary.json", model_summary)
    print(json.dumps(model_summary, indent=2))

    epochs = int(training_cfg.get("epochs", 100))
    gradient_clip_norm = training_cfg.get("gradient_clip_norm")
    gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)
    bad_epochs = 0
    patience = training_cfg.get("early_stop_patience")
    patience = None if patience is None else int(patience)
    prior_use_hr_topography = bool(config["model"].get("prior_use_hr_topography", False))

    for epoch in range(start_epoch, epochs):
        prior_model.train()
        totals = {
            "total_loss": 0.0,
            "latent_loss": 0.0,
            "latent_kl_loss": 0.0,
            "latent_mean_loss": 0.0,
            "occurrence_loss": 0.0,
            "amount_loss": 0.0,
            "raw_loss": 0.0,
            "log_loss": 0.0,
        }
        batch_count = 0

        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            mu_q, logvar_q = frozen_backbone.encode_posterior(batch["y_hr"])
            posterior_target = {"mu_q": mu_q, "logvar_q": logvar_q}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16,
                enabled=bool(amp_enabled and device.type == "cuda"),
            ):
                prior_output = prior_model(
                    batch["x_lr"],
                    batch["z_hr"] if prior_use_hr_topography else None,
                    **({"sample_prior": True} if prior_variant == "gaussian" else {}),
                )
                latent_for_decode = (
                    prior_output["z_hat"]
                    if prior_variant == "deterministic"
                    else prior_output["z_p"]
                )
                decoded_output = frozen_backbone.decode_latent(
                    latent_for_decode, z_hr=batch["z_hr"]
                )
                losses = loss_fn(prior_output, posterior_target, decoded_output, batch)
                total_loss = losses["total_loss"]

            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
                if gradient_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    clip_grad_norm_(prior_model.parameters(), gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                if gradient_clip_norm is not None:
                    clip_grad_norm_(prior_model.parameters(), gradient_clip_norm)
                optimizer.step()

            for key in totals:
                totals[key] += float(losses[key].detach().item())
            batch_count += 1

        row = _row_with_defaults(epoch, phase=prior_variant)
        row["train_generator_loss"] = totals["total_loss"] / max(batch_count, 1)
        row["train_latent_loss"] = totals["latent_loss"] / max(batch_count, 1)
        row["train_latent_kl_loss"] = totals["latent_kl_loss"] / max(batch_count, 1)
        row["train_latent_mean_loss"] = totals["latent_mean_loss"] / max(batch_count, 1)
        row["train_occurrence_loss"] = totals["occurrence_loss"] / max(batch_count, 1)
        row["train_amount_loss"] = totals["amount_loss"] / max(batch_count, 1)
        row["train_raw_loss"] = totals["raw_loss"] / max(batch_count, 1)
        row["train_log_loss"] = totals["log_loss"] / max(batch_count, 1)

        val_metrics = evaluate_latent_prior(
            prior_model,
            frozen_backbone,
            val_loader,
            device=device,
            amp_enabled=amp_enabled,
            wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
            prior_variant=prior_variant,
            prior_use_hr_topography=prior_use_hr_topography,
            jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
        )
        row["val_full_rmse"] = val_metrics["full"]["rmse"]
        row["val_jja_rmse"] = val_metrics["jja"]["rmse"]
        row["val_full_wet_fraction_bias"] = val_metrics["full"]["wet_fraction_bias"]
        row["val_jja_wet_fraction_bias"] = val_metrics["jja"]["wet_fraction_bias"]
        row["val_full_occurrence_f1"] = val_metrics["full"]["occurrence_f1"]
        row["val_jja_occurrence_f1"] = val_metrics["jja"]["occurrence_f1"]
        row["val_full_latent_mean_error"] = val_metrics["full"]["latent_mean_error"]
        row["val_jja_latent_mean_error"] = val_metrics["jja"]["latent_mean_error"]
        history.append(row)

        metrics_payload = {
            "val_full_rmse": row["val_full_rmse"],
            "val_jja_rmse": row["val_jja_rmse"],
            "val_full_occurrence_f1": row["val_full_occurrence_f1"],
            "val_jja_occurrence_f1": row["val_jja_occurrence_f1"],
            "val_full_latent_mean_error": row["val_full_latent_mean_error"],
            "val_jja_latent_mean_error": row["val_jja_latent_mean_error"],
        }

        save_checkpoint(
            run_dirs["models"] / "last.pt",
            generator=prior_model,
            critic=None,
            optimizer_g=optimizer,
            optimizer_c=None,
            epoch=epoch,
            metrics=metrics_payload,
            config=config,
            normalization_stats=stats.to_dict(),
        )
        if row["val_full_rmse"] < best_full_rmse:
            best_full_rmse = float(row["val_full_rmse"])
            save_checkpoint(
                run_dirs["models"] / "best_full1998_rmse.pt",
                generator=prior_model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_payload,
                config=config,
                normalization_stats=stats.to_dict(),
            )
        if row["val_jja_rmse"] < best_jja_rmse:
            best_jja_rmse = float(row["val_jja_rmse"])
            bad_epochs = 0
            save_checkpoint(
                run_dirs["models"] / "best_jja_rmse.pt",
                generator=prior_model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=metrics_payload,
                config=config,
                normalization_stats=stats.to_dict(),
            )
            _save_preview(val_metrics, run_dirs["run"] / "preview_best_jja_rmse.npz")
        else:
            bad_epochs += 1

        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        save_metric_plot(history, run_dirs["run"] / "metrics.png")
        save_json(
            run_dirs["run"] / "summary.json",
            {
                "best_full_rmse": best_full_rmse,
                "best_jja_rmse": best_jja_rmse,
                "last_epoch": epoch,
                "prior_variant": prior_variant,
                "stage1_backbone_run": stage1_config.get("run_name"),
            },
        )
        print(json.dumps(row, indent=2))

        if patience is not None and bad_epochs >= patience:
            print(f"Early stopping triggered after {bad_epochs} non-improving epochs.")
            break


if __name__ == "__main__":
    main()
