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

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from geosciai2026.config import load_config, resolve_device, save_config_copy, set_seed
from geosciai2026.data import manifest_to_dict
from geosciai2026.experiment import (
    build_model_pair,
    make_eval_loader,
    make_train_loader,
    prepare_datasets,
    resolve_run_dirs,
)
from geosciai2026.training import (
    count_parameters,
    evaluate_generator,
    load_checkpoint,
    predict_ensemble_outputs,
    run_content_pretrain_epoch,
    run_deterministic_epoch,
    run_gan_epoch,
    save_checkpoint,
    save_json,
    save_metrics_csv,
)
from geosciai2026.training.checkpointing import save_metric_plot
from geosciai2026.training.engine import make_grad_scaler


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a GeoSciAI2026 model.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/wgangp_v1.yaml",
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional checkpoint path to resume from.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional device override, e.g. cuda:1 or cuda:2.",
    )
    return parser.parse_args()


def _model_family(config: dict[str, object]) -> str:
    return str(config.get("model", {}).get("family", "wgangp")).lower()


def _validation_ensemble_size(config: dict[str, object]) -> int:
    validation_cfg = config.get("validation", {})
    training_cfg = config["training"]
    return int(validation_cfg.get("ensemble_size", training_cfg.get("val_ensemble_size", 1)))


def _build_loss_weights(config: dict[str, object], *, stage: str) -> dict[str, float]:
    family = _model_family(config)
    training_cfg = config["training"]
    if family == "geotrunet":
        weights = {
            key: float(value)
            for key, value in training_cfg.get(
                "loss_weights",
                {"occurrence": 4.0, "amount": 2.0, "raw": 100.0, "log": 10.0},
            ).items()
        }
        weights["adversarial"] = 0.0
        return weights

    loss_weights = training_cfg.get("loss_weights")
    if isinstance(loss_weights, dict):
        weights = {key: float(value) for key, value in loss_weights.items()}
    else:
        if stage == "content":
            weights = {
                "occurrence": 0.0,
                "amount": 0.0,
                "raw": 1.0,
                "log": float(training_cfg.get("warm_start_log_weight", 0.1)),
                "adversarial": 0.0,
            }
        else:
            weights = {
                "occurrence": 0.0,
                "amount": 0.0,
                "raw": float(training_cfg.get("raw_content_weight", 100.0)),
                "log": float(training_cfg.get("log_content_weight", 10.0)),
                "adversarial": 1.0,
            }
    if stage == "content":
        weights["adversarial"] = 0.0
    return weights


def _compute_occurrence_pos_weight(train_dataset, config: dict[str, object]) -> float:
    configured = config["training"].get("occurrence_pos_weight")
    if configured is not None:
        return float(configured)
    wet_target = getattr(train_dataset, "wet_target", None)
    if wet_target is None:
        return 1.0
    wet_fraction = float(wet_target.float().mean().item())
    wet_fraction = min(max(wet_fraction, 1e-6), 1.0 - 1e-6)
    return (1.0 - wet_fraction) / wet_fraction


def _to_numpy_preview(tensor: torch.Tensor) -> np.ndarray:
    return tensor[:4].detach().cpu().numpy().astype(np.float32, copy=False)


def save_validation_preview(
    generator,
    loader,
    out_path: Path,
    *,
    device,
    amp_enabled,
    ensemble_size,
):
    first_batch = next(iter(loader))
    first_batch = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in first_batch.items()
    }
    predictions = predict_ensemble_outputs(
        generator,
        first_batch["x_lr"],
        first_batch["z_hr"],
        ensemble_size=ensemble_size,
        device=device,
        amp_enabled=amp_enabled,
    )
    payload = {
        "rain_prediction": _to_numpy_preview(predictions["rain"]),
        "target": _to_numpy_preview(first_batch["y_hr"]),
        "year": first_batch["year"][:4].detach().cpu().numpy(),
        "timestep": first_batch["timestep"][:4].detach().cpu().numpy(),
    }
    if "occ_prob" in predictions:
        payload["occ_prob"] = _to_numpy_preview(predictions["occ_prob"])
    if "amount_raw" in predictions:
        payload["amount_raw"] = _to_numpy_preview(predictions["amount_raw"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def _row_with_defaults(epoch: int, phase: str) -> dict[str, float | str]:
    return {
        "epoch": float(epoch),
        "phase": phase,
        "train_generator_loss": float("nan"),
        "train_critic_loss": float("nan"),
        "train_occurrence_loss": float("nan"),
        "train_amount_loss": float("nan"),
        "train_raw_loss": float("nan"),
        "train_log_loss": float("nan"),
        "train_gradient_penalty": float("nan"),
        "train_adversarial_loss": float("nan"),
        "val_full_rmse": float("nan"),
        "val_jja_rmse": float("nan"),
    }


def _optimizer_pair(config: dict[str, object], generator, critic):
    family = _model_family(config)
    training_cfg = config["training"]
    if family == "geotrunet":
        optimizer_g = optim.AdamW(
            generator.parameters(),
            lr=float(training_cfg.get("learning_rate", 1e-4)),
            weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
        )
        return optimizer_g, None

    optimizer_g = optim.Adam(
        generator.parameters(),
        lr=float(training_cfg["learning_rate_g"]),
        betas=tuple(float(x) for x in training_cfg["betas"]),
    )
    optimizer_c = optim.Adam(
        critic.parameters(),
        lr=float(training_cfg["learning_rate_c"]),
        betas=tuple(float(x) for x in training_cfg["betas"]),
    )
    return optimizer_g, optimizer_c


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.device:
        config["device"] = args.device
    set_seed(int(config["seed"]))
    device = resolve_device(config.get("device", "cuda:1"))
    amp_enabled = bool(config.get("amp", False))
    family = _model_family(config)
    run_dirs = resolve_run_dirs(config, root=ROOT)

    loaded, manifests, stats, datasets = prepare_datasets(
        config, root=ROOT, include_hidden_eval=False
    )
    del loaded

    occurrence_pos_weight = _compute_occurrence_pos_weight(datasets["train"], config)
    config.setdefault("training", {})["occurrence_pos_weight"] = occurrence_pos_weight
    save_config_copy(config, run_dirs["run"] / "config.yaml")
    save_json(run_dirs["run"] / "normalization_stats.json", stats.to_dict())
    save_json(
        run_dirs["run"] / "split_manifest.json",
        {name: manifest_to_dict(refs) for name, refs in manifests.items()},
    )

    content_loader = make_train_loader(config, datasets["train"], phase="content")
    gan_loader = make_train_loader(config, datasets["train"], phase="gan")
    val_loader = make_eval_loader(config, datasets["val"])

    generator, critic = build_model_pair(config)
    generator = generator.to(device)
    if critic is not None:
        critic = critic.to(device)

    optimizer_g, optimizer_c = _optimizer_pair(config, generator, critic)
    scaler_g = make_grad_scaler(device, amp_enabled)
    scaler_c = make_grad_scaler(device, amp_enabled)

    start_epoch = 0
    history: list[dict[str, float | str]] = []
    best_jja_rmse = float("inf")
    best_full_rmse = float("inf")

    if args.resume:
        checkpoint = load_checkpoint(
            args.resume,
            generator=generator,
            critic=critic,
            optimizer_g=optimizer_g,
            optimizer_c=optimizer_c,
            map_location=device,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        saved_metrics = checkpoint.get("metrics", {})
        best_jja_rmse = float(saved_metrics.get("val_jja_rmse", best_jja_rmse))
        best_full_rmse = float(saved_metrics.get("val_full_rmse", best_full_rmse))

    model_summary = {
        "generator_parameters": count_parameters(generator),
        "critic_parameters": count_parameters(critic) if critic is not None else 0,
        "occurrence_pos_weight": occurrence_pos_weight,
    }
    save_json(run_dirs["run"] / "model_summary.json", model_summary)
    print(json.dumps({"device": str(device), **model_summary}, indent=2))

    training_cfg = config["training"]
    amount_loss_type = str(training_cfg.get("amount_loss", "l1"))
    field_loss_type = str(training_cfg.get("field_loss", "mse"))
    gradient_clip_norm = training_cfg.get("gradient_clip_norm")
    gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)
    val_ensemble_size = _validation_ensemble_size(config)

    if family == "geotrunet":
        total_epochs = int(training_cfg.get("epochs", 60))
        early_stop_patience = training_cfg.get("early_stop_patience")
        early_stop_patience = None if early_stop_patience is None else int(early_stop_patience)
        bad_epochs = 0
        loss_weights = _build_loss_weights(config, stage="content")

        for epoch in range(start_epoch, total_epochs):
            train_metrics = run_deterministic_epoch(
                generator,
                content_loader,
                optimizer_g,
                device=device,
                amp_enabled=amp_enabled,
                loss_weights=loss_weights,
                occurrence_pos_weight=occurrence_pos_weight,
                amount_loss_type=amount_loss_type,
                scaler=scaler_g,
                gradient_clip_norm=gradient_clip_norm,
                field_loss_type=field_loss_type,
            )
            row = _row_with_defaults(epoch, "deterministic")
            row["train_generator_loss"] = train_metrics["generator_loss"]
            row["train_occurrence_loss"] = train_metrics.get("occurrence_loss", float("nan"))
            row["train_amount_loss"] = train_metrics.get("amount_loss", float("nan"))
            row["train_raw_loss"] = train_metrics["raw_loss"]
            row["train_log_loss"] = train_metrics["log_loss"]

            val_metrics = evaluate_generator(
                generator,
                val_loader,
                device=device,
                amp_enabled=amp_enabled,
                ensemble_size=val_ensemble_size,
                jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
            )
            row["val_full_rmse"] = val_metrics["full_rmse"]
            row["val_jja_rmse"] = val_metrics["jja_rmse"]
            history.append(row)
            save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
            save_metric_plot(history, run_dirs["run"] / "metrics.png")

            checkpoint_metrics = {
                "phase": row["phase"],
                "val_full_rmse": row["val_full_rmse"],
                "val_jja_rmse": row["val_jja_rmse"],
            }
            save_checkpoint(
                run_dirs["models"] / "last.pt",
                generator=generator,
                critic=None,
                optimizer_g=optimizer_g,
                optimizer_c=None,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats=stats.to_dict(),
            )

            if row["val_full_rmse"] < best_full_rmse:
                best_full_rmse = row["val_full_rmse"]
                save_checkpoint(
                    run_dirs["models"] / "best_full1998_rmse.pt",
                    generator=generator,
                    critic=None,
                    optimizer_g=optimizer_g,
                    optimizer_c=None,
                    epoch=epoch,
                    metrics=checkpoint_metrics,
                    config=config,
                    normalization_stats=stats.to_dict(),
                )

            if row["val_jja_rmse"] < best_jja_rmse:
                best_jja_rmse = row["val_jja_rmse"]
                bad_epochs = 0
                save_checkpoint(
                    run_dirs["models"] / "best_jja_rmse.pt",
                    generator=generator,
                    critic=None,
                    optimizer_g=optimizer_g,
                    optimizer_c=None,
                    epoch=epoch,
                    metrics=checkpoint_metrics,
                    config=config,
                    normalization_stats=stats.to_dict(),
                )
                save_validation_preview(
                    generator,
                    val_loader,
                    run_dirs["run"] / "best_jja_preview.npz",
                    device=device,
                    amp_enabled=amp_enabled,
                    ensemble_size=val_ensemble_size,
                )
            else:
                bad_epochs += 1

            print(json.dumps(row, indent=2))
            if early_stop_patience is not None and bad_epochs >= early_stop_patience:
                print(
                    json.dumps(
                        {
                            "message": "Early stopping triggered during deterministic training",
                            "epoch": epoch,
                            "bad_epochs": bad_epochs,
                            "patience": early_stop_patience,
                        },
                        indent=2,
                    )
                )
                break
        return

    content_epochs = int(
        training_cfg.get("content_pretrain_epochs", training_cfg.get("warm_start_epochs", 0))
    )
    gan_epochs = int(training_cfg.get("gan_finetune_epochs", training_cfg.get("gan_epochs", 0)))
    total_epochs = content_epochs + gan_epochs
    content_loss_weights = _build_loss_weights(config, stage="content")
    gan_loss_weights = _build_loss_weights(config, stage="gan")
    gan_patience = training_cfg.get("gan_early_stop_patience")
    gan_patience = None if gan_patience is None else int(gan_patience)
    gan_bad_epochs = 0

    for epoch in range(start_epoch, total_epochs):
        if epoch < content_epochs:
            train_metrics = run_content_pretrain_epoch(
                generator,
                content_loader,
                optimizer_g,
                device=device,
                amp_enabled=amp_enabled,
                loss_weights=content_loss_weights,
                occurrence_pos_weight=occurrence_pos_weight,
                amount_loss_type=amount_loss_type,
                scaler=scaler_g,
                gradient_clip_norm=gradient_clip_norm,
                field_loss_type=field_loss_type,
            )
            row = _row_with_defaults(epoch, "content")
        else:
            train_metrics = run_gan_epoch(
                generator,
                critic,
                gan_loader,
                optimizer_g,
                optimizer_c,
                device=device,
                amp_enabled=amp_enabled,
                gradient_penalty_weight=float(training_cfg["gradient_penalty_weight"]),
                critic_steps=int(training_cfg["critic_steps"]),
                train_ensemble_size=int(training_cfg["train_ensemble_size"]),
                loss_weights=gan_loss_weights,
                occurrence_pos_weight=occurrence_pos_weight,
                amount_loss_type=amount_loss_type,
                scaler_g=scaler_g,
                scaler_c=scaler_c,
                gradient_clip_norm_g=gradient_clip_norm,
                gradient_clip_norm_c=gradient_clip_norm,
                field_loss_type=field_loss_type,
            )
            row = _row_with_defaults(epoch, "gan")
            row["train_critic_loss"] = train_metrics["critic_loss"]
            row["train_gradient_penalty"] = train_metrics["gradient_penalty"]
            row["train_adversarial_loss"] = train_metrics["adversarial_loss"]

        row["train_generator_loss"] = train_metrics["generator_loss"]
        row["train_occurrence_loss"] = train_metrics.get("occurrence_loss", float("nan"))
        row["train_amount_loss"] = train_metrics.get("amount_loss", float("nan"))
        row["train_raw_loss"] = train_metrics["raw_loss"]
        row["train_log_loss"] = train_metrics["log_loss"]

        val_metrics = evaluate_generator(
            generator,
            val_loader,
            device=device,
            amp_enabled=amp_enabled,
            ensemble_size=val_ensemble_size,
            jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
        )
        row["val_full_rmse"] = val_metrics["full_rmse"]
        row["val_jja_rmse"] = val_metrics["jja_rmse"]
        history.append(row)
        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        save_metric_plot(history, run_dirs["run"] / "metrics.png")

        checkpoint_metrics = {
            "phase": row["phase"],
            "val_full_rmse": row["val_full_rmse"],
            "val_jja_rmse": row["val_jja_rmse"],
        }
        save_checkpoint(
            run_dirs["models"] / "last.pt",
            generator=generator,
            critic=critic,
            optimizer_g=optimizer_g,
            optimizer_c=optimizer_c,
            epoch=epoch,
            metrics=checkpoint_metrics,
            config=config,
            normalization_stats=stats.to_dict(),
        )

        if row["val_full_rmse"] < best_full_rmse:
            best_full_rmse = row["val_full_rmse"]
            save_checkpoint(
                run_dirs["models"] / "best_full1998_rmse.pt",
                generator=generator,
                critic=critic,
                optimizer_g=optimizer_g,
                optimizer_c=optimizer_c,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats=stats.to_dict(),
            )

        if row["val_jja_rmse"] < best_jja_rmse:
            best_jja_rmse = row["val_jja_rmse"]
            save_checkpoint(
                run_dirs["models"] / "best_jja_rmse.pt",
                generator=generator,
                critic=critic,
                optimizer_g=optimizer_g,
                optimizer_c=optimizer_c,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats=stats.to_dict(),
            )
            save_validation_preview(
                generator,
                val_loader,
                run_dirs["run"] / "best_jja_preview.npz",
                device=device,
                amp_enabled=amp_enabled,
                ensemble_size=val_ensemble_size,
            )
            if row["phase"] == "gan":
                gan_bad_epochs = 0
        elif row["phase"] == "gan":
            gan_bad_epochs += 1

        print(json.dumps(row, indent=2))
        if row["phase"] == "gan" and gan_patience is not None and gan_bad_epochs >= gan_patience:
            print(
                json.dumps(
                    {
                        "message": "Early stopping triggered during GAN fine-tuning",
                        "epoch": epoch,
                        "gan_bad_epochs": gan_bad_epochs,
                        "gan_patience": gan_patience,
                    },
                    indent=2,
                )
            )
            break


if __name__ == "__main__":
    main()
