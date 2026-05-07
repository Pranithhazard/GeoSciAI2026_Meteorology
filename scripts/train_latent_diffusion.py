#!/usr/bin/env python3
# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import math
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
from geosciai2026.data import LR_CHANNEL_ORDER, LR_CHANNEL_ORDER_NO_RAIN, manifest_to_dict
from geosciai2026.data.latent_prior import prepare_latent_prior_datasets
from geosciai2026.eval.latent_diffusion import evaluate_latent_diffusion
from geosciai2026.experiment import resolve_run_dirs
from geosciai2026.models import ConditionalLatentDiffusionModel
from geosciai2026.models.latent_prior_net import load_frozen_stage1_backbone
from geosciai2026.training.checkpointing import (
    load_checkpoint,
    save_checkpoint,
    save_json,
    save_metric_plot,
    save_metrics_csv,
)
from geosciai2026.training.engine import count_parameters
from geosciai2026.training.losses import (
    log_content_loss,
    masked_amount_loss,
    occurrence_bce_loss,
    raw_content_loss,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the frozen-backbone latent diffusion model."
    )
    parser.add_argument(
        "--config", type=str, default="configs/stage2b_latent_diffusion_a2_with_lrrain.yaml"
    )
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


class DiffusionReconstructionLoss:
    def __init__(
        self,
        *,
        occurrence_positive_weight: float,
        amount_loss_type: str,
        field_loss_type: str,
        weights: dict[str, float],
    ) -> None:
        self.occurrence_positive_weight = float(occurrence_positive_weight)
        self.amount_loss_type = str(amount_loss_type)
        self.field_loss_type = str(field_loss_type)
        self.weights = {key: float(value) for key, value in weights.items()}

    def __call__(
        self,
        decoded_output: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        raw_loss = raw_content_loss(
            decoded_output["rain_recon"],
            batch["y_hr"],
            loss_type=self.field_loss_type,
        )
        log_loss = log_content_loss(decoded_output["rain_recon"], batch["y_hr"], loss_type="mse")
        occurrence_loss = occurrence_bce_loss(
            decoded_output["occurrence_logits"],
            batch["wet_target"],
            positive_weight=self.occurrence_positive_weight,
        )
        amount_loss = masked_amount_loss(
            decoded_output["amount_log"],
            batch["amount_target_log"],
            batch["wet_target"],
            loss_type=self.amount_loss_type,
        )
        total = raw_loss * self.weights.get("raw", 0.0)
        total = total + log_loss * self.weights.get("log", 0.0)
        total = total + occurrence_loss * self.weights.get("occurrence", 0.0)
        total = total + amount_loss * self.weights.get("amount", 0.0)
        return {
            "total_loss": total,
            "raw_loss": raw_loss,
            "log_loss": log_loss,
            "occurrence_loss": occurrence_loss,
            "amount_loss": amount_loss,
        }


def _autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def _lr_channels(config: dict[str, object]) -> int:
    if bool(config["model"].get("use_lr_rain", False)):
        return len(LR_CHANNEL_ORDER)
    return len(LR_CHANNEL_ORDER_NO_RAIN)


def _row_with_defaults(epoch: int, *, phase: str) -> dict[str, float | str]:
    return {
        "epoch": float(epoch),
        "phase": phase,
        "train_generator_loss": float("nan"),
        "train_critic_loss": float("nan"),
        "train_diffusion_loss": float("nan"),
        "train_x0_loss": float("nan"),
        "train_reconstruction_loss": float("nan"),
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
        "val_full_latent_mean_error_scaled": float("nan"),
        "val_jja_latent_mean_error_scaled": float("nan"),
        "val_full_posterior_decode_rmse": float("nan"),
        "val_jja_posterior_decode_rmse": float("nan"),
    }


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
        "diffusion_prediction": arrays["diffusion_prediction"][:4].astype(np.float32, copy=False),
        "target": arrays["target"][:4].astype(np.float32, copy=False),
        "latent_target": arrays["latent_target"][:4].astype(np.float32, copy=False),
        "latent_prediction": arrays["latent_prediction"][:4].astype(np.float32, copy=False),
        "latent_target_scaled": arrays["latent_target_scaled"][:4].astype(np.float32, copy=False),
        "latent_prediction_scaled": arrays["latent_prediction_scaled"][:4].astype(
            np.float32, copy=False
        ),
        "year": arrays["year"][:4],
        "timestep": arrays["timestep"][:4],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)


def _build_diffusion_model(
    config: dict[str, object], *, latent_channels: int, latent_hw: tuple[int, int]
):
    model_cfg = config["model"]
    diffusion_cfg = config["diffusion"]
    expected_latent_channels = int(model_cfg.get("latent_channels", latent_channels))
    expected_latent_hw = tuple(int(x) for x in model_cfg.get("latent_hw", latent_hw))
    if expected_latent_channels != latent_channels or expected_latent_hw != latent_hw:
        raise ValueError(
            "Stage-2b config latent shape does not match the frozen Stage-1 backbone: "
            f"config=({expected_latent_channels}, {expected_latent_hw}), "
            f"backbone=({latent_channels}, {latent_hw})"
        )

    return ConditionalLatentDiffusionModel(
        lr_channels=_lr_channels(config),
        prior_use_hr_topography=bool(model_cfg.get("prior_use_hr_topography", False)),
        hr_topography_channels=1,
        temporal_window=int(model_cfg.get("temporal_window", 8)),
        temporal_compression=str(model_cfg.get("temporal_compression", "average")),
        base_channels=int(model_cfg.get("base_channels", 32)),
        recurrent_channels=tuple(int(x) for x in model_cfg.get("recurrent_channels", [32, 64, 64])),
        latent_feature_channels=int(model_cfg.get("latent_feature_channels", 32)),
        cond_channels=int(model_cfg.get("cond_channels", 32)),
        latent_channels=latent_channels,
        latent_hw=latent_hw,
        dropout=float(model_cfg.get("dropout", 0.15)),
        recurrent_dropout=float(model_cfg.get("recurrent_dropout", 0.0)),
        denoiser_base_channels=int(model_cfg.get("denoiser_base_channels", 64)),
        time_embed_dim=int(model_cfg.get("time_embed_dim", 128)),
        diffusion_num_train_timesteps=int(diffusion_cfg.get("num_train_timesteps", 200)),
        diffusion_beta_schedule=str(diffusion_cfg.get("beta_schedule", "linear")),
        diffusion_linear_start=float(diffusion_cfg.get("linear_start", 1.0e-4)),
        diffusion_linear_end=float(diffusion_cfg.get("linear_end", 2.0e-2)),
        p_uncond=float(diffusion_cfg.get("p_uncond", 0.1)),
        guidance_scale=float(diffusion_cfg.get("guidance_scale", 1.0)),
        ddim_eta=float(diffusion_cfg.get("eta", 0.0)),
        latent_scaling_enabled=bool(model_cfg.get("use_latent_scaling", True)),
    )


def _load_latent_scaling(path: Path) -> dict[str, float | bool | str] | None:
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload


def _compute_latent_scaling(
    loader: DataLoader,
    frozen_backbone,
    *,
    device: torch.device,
) -> dict[str, float | bool | str]:
    sum_mu = 0.0
    sumsq_mu = 0.0
    count = 0
    with torch.no_grad():
        for batch in loader:
            batch = {
                key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            mu_q, _ = frozen_backbone.encode_posterior(batch["y_hr"])
            mu_q64 = mu_q.detach().double()
            sum_mu += float(mu_q64.sum().item())
            sumsq_mu += float((mu_q64.square()).sum().item())
            count += int(mu_q64.numel())
    mean = sum_mu / max(count, 1)
    var = max(sumsq_mu / max(count, 1) - mean * mean, 1.0e-12)
    scale_factor = math.sqrt(var)
    return {
        "enabled": True,
        "method": "scalar_std",
        "count": int(count),
        "mean": float(mean),
        "variance": float(var),
        "scale_factor": float(scale_factor),
    }


def _resolve_latent_scaling(
    config: dict[str, object],
    loader: DataLoader,
    frozen_backbone,
    *,
    device: torch.device,
    path: Path,
) -> dict[str, float | bool | str]:
    if not bool(config["model"].get("use_latent_scaling", True)):
        payload = {
            "enabled": False,
            "method": "identity",
            "count": 0,
            "mean": 0.0,
            "variance": 1.0,
            "scale_factor": 1.0,
        }
        save_json(path, payload)
        return payload
    cached = _load_latent_scaling(path)
    if cached is not None:
        return cached
    payload = _compute_latent_scaling(loader, frozen_backbone, device=device)
    save_json(path, payload)
    return payload


def _resolve_loss_weights(training_cfg: dict[str, object]) -> dict[str, float]:
    explicit = training_cfg.get("loss_weights")
    if explicit is not None:
        return {
            "eps": float(explicit.get("eps", 1.0)),
            "x0": float(explicit.get("x0", 0.0)),
            "occurrence": float(explicit.get("occurrence", 0.0)),
            "amount": float(explicit.get("amount", 0.0)),
            "raw": float(explicit.get("raw", 0.0)),
            "log": float(explicit.get("log", 0.0)),
        }

    use_reconstruction_loss = bool(training_cfg.get("use_reconstruction_loss", False))
    reconstruction_weights = training_cfg.get(
        "reconstruction_loss_weights",
        {"occurrence": 4.0, "amount": 2.0, "raw": 100.0, "log": 10.0},
    )
    return {
        "eps": 1.0,
        "x0": 0.0,
        "occurrence": (
            float(reconstruction_weights.get("occurrence", 0.0)) if use_reconstruction_loss else 0.0
        ),
        "amount": (
            float(reconstruction_weights.get("amount", 0.0)) if use_reconstruction_loss else 0.0
        ),
        "raw": float(reconstruction_weights.get("raw", 0.0)) if use_reconstruction_loss else 0.0,
        "log": float(reconstruction_weights.get("log", 0.0)) if use_reconstruction_loss else 0.0,
    }


def _uses_decoded_aux_loss(loss_weights: dict[str, float]) -> bool:
    return any(loss_weights.get(name, 0.0) > 0.0 for name in ("occurrence", "amount", "raw", "log"))


def _x0_loss(prediction: torch.Tensor, target: torch.Tensor, *, loss_type: str) -> torch.Tensor:
    if loss_type == "huber":
        return F.huber_loss(prediction, target)
    if loss_type == "l1":
        return F.l1_loss(prediction, target)
    if loss_type == "mse":
        return F.mse_loss(prediction, target)
    raise ValueError(f"Unsupported x0 loss type: {loss_type}")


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
    diffusion_cfg = config["diffusion"]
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
    diffusion_model = _build_diffusion_model(
        config,
        latent_channels=frozen_backbone.latent_channels,
        latent_hw=frozen_backbone.latent_hw,
    ).to(device)

    latent_scaling_path = run_dirs["run"] / "latent_scaling.json"
    latent_scaling = _resolve_latent_scaling(
        config,
        train_loader,
        frozen_backbone,
        device=device,
        path=latent_scaling_path,
    )
    diffusion_model.set_latent_scale_factor(float(latent_scaling["scale_factor"]))

    optimizer = optim.AdamW(
        diffusion_model.parameters(),
        lr=float(training_cfg.get("learning_rate", 1.0e-4)),
        weight_decay=float(training_cfg.get("weight_decay", 1.0e-4)),
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=bool(amp_enabled and device.type == "cuda"),
    )

    loss_weights = _resolve_loss_weights(training_cfg)
    use_reconstruction_loss = _uses_decoded_aux_loss(loss_weights)
    recon_loss_fn = DiffusionReconstructionLoss(
        occurrence_positive_weight=occurrence_pos_weight,
        amount_loss_type=str(training_cfg.get("amount_loss", "huber")),
        field_loss_type=str(training_cfg.get("field_loss", "mse")),
        weights={
            "occurrence": loss_weights["occurrence"],
            "amount": loss_weights["amount"],
            "raw": loss_weights["raw"],
            "log": loss_weights["log"],
        },
    )
    x0_loss_type = str(training_cfg.get("x0_loss", "huber"))

    start_epoch = 0
    best_full_rmse = float("inf")
    best_jja_rmse = float("inf")
    history: list[dict[str, float | str]] = []

    if args.resume:
        checkpoint = load_checkpoint(
            args.resume,
            generator=diffusion_model,
            optimizer_g=optimizer,
            map_location=device,
        )
        start_epoch = int(checkpoint.get("epoch", 0)) + 1
        saved_metrics = checkpoint.get("metrics", {})
        best_full_rmse = float(saved_metrics.get("val_full_rmse", best_full_rmse))
        best_jja_rmse = float(saved_metrics.get("val_jja_rmse", best_jja_rmse))
        checkpoint_scaling = checkpoint.get("latent_scaling")
        if checkpoint_scaling is not None:
            latent_scaling = checkpoint_scaling
            diffusion_model.set_latent_scale_factor(float(latent_scaling.get("scale_factor", 1.0)))
            save_json(latent_scaling_path, latent_scaling)

    model_summary = {
        "model_parameters": count_parameters(diffusion_model),
        "occurrence_pos_weight": occurrence_pos_weight,
        "device": str(device),
        "stage1_backbone_run": stage1_config.get("run_name"),
        "stage1_backbone_checkpoint_epoch": stage1_checkpoint.get("epoch"),
        "decoder_use_hr_topography": frozen_backbone.decoder_use_hr_topography,
        "prior_use_hr_topography": bool(config["model"].get("prior_use_hr_topography", False)),
        "use_lr_rain": bool(config["model"].get("use_lr_rain", False)),
        "use_latent_scaling": bool(config["model"].get("use_latent_scaling", True)),
        "latent_scale_factor": float(diffusion_model.latent_scale_factor),
        "use_reconstruction_loss": use_reconstruction_loss,
        "loss_weights": loss_weights,
        "validation_sample_seed": validation_cfg.get("sample_seed"),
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
    guidance_scale = float(diffusion_cfg.get("guidance_scale", 1.0))
    sampling_steps = int(diffusion_cfg.get("sampling_steps", 25))
    sampling_seed = validation_cfg.get("sample_seed")
    sampling_seed = None if sampling_seed is None else int(sampling_seed)

    for epoch in range(start_epoch, epochs):
        diffusion_model.train()
        totals = {
            "total_loss": 0.0,
            "diffusion_loss": 0.0,
            "x0_loss": 0.0,
            "reconstruction_loss": 0.0,
            "occurrence_loss": 0.0,
            "amount_loss": 0.0,
            "raw_loss": 0.0,
            "log_loss": 0.0,
        }
        batch_count = 0

        for batch in train_loader:
            batch = {
                key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
                for key, value in batch.items()
            }
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                mu_q, _ = frozen_backbone.encode_posterior(batch["y_hr"])
                mu_q_scaled = diffusion_model.scale_latent(mu_q)

            noise = torch.randn_like(mu_q_scaled)
            timesteps = torch.randint(
                0,
                diffusion_model.schedule.num_train_timesteps,
                (mu_q_scaled.size(0),),
                device=device,
                dtype=torch.long,
            )

            with _autocast_context(device, amp_enabled):
                z_t = diffusion_model.schedule.q_sample(mu_q_scaled, timesteps, noise)
                cond = diffusion_model.condition(
                    batch["x_lr"],
                    batch["z_hr"] if prior_use_hr_topography else None,
                )
                cond = diffusion_model.sample_condition_dropout(cond)
                eps_hat = diffusion_model.denoise(z_t, timesteps, cond)

                diffusion_loss = F.mse_loss(eps_hat, noise)
                total_loss = diffusion_loss * loss_weights["eps"]

                x0_hat_scaled = diffusion_model.predict_x0_scaled(z_t, timesteps, eps_hat)
                x0_loss = diffusion_loss * 0.0
                if loss_weights["x0"] > 0.0:
                    x0_loss = _x0_loss(x0_hat_scaled, mu_q_scaled, loss_type=x0_loss_type)
                    total_loss = total_loss + x0_loss * loss_weights["x0"]

                occurrence_loss = diffusion_loss * 0.0
                amount_loss = diffusion_loss * 0.0
                raw_loss = diffusion_loss * 0.0
                log_loss = diffusion_loss * 0.0
                reconstruction_loss = diffusion_loss * 0.0

                if use_reconstruction_loss:
                    decoded = frozen_backbone.decode_latent(
                        diffusion_model.unscale_latent(x0_hat_scaled),
                        z_hr=batch["z_hr"],
                    )
                    recon_losses = recon_loss_fn(decoded, batch)
                    reconstruction_loss = recon_losses["total_loss"]
                    occurrence_loss = recon_losses["occurrence_loss"]
                    amount_loss = recon_losses["amount_loss"]
                    raw_loss = recon_losses["raw_loss"]
                    log_loss = recon_losses["log_loss"]
                    total_loss = total_loss + reconstruction_loss

            if scaler.is_enabled():
                scaler.scale(total_loss).backward()
                if gradient_clip_norm is not None:
                    scaler.unscale_(optimizer)
                    clip_grad_norm_(diffusion_model.parameters(), gradient_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                total_loss.backward()
                if gradient_clip_norm is not None:
                    clip_grad_norm_(diffusion_model.parameters(), gradient_clip_norm)
                optimizer.step()

            totals["total_loss"] += float(total_loss.detach().item())
            totals["diffusion_loss"] += float(diffusion_loss.detach().item())
            totals["x0_loss"] += float(x0_loss.detach().item())
            totals["reconstruction_loss"] += float(reconstruction_loss.detach().item())
            totals["occurrence_loss"] += float(occurrence_loss.detach().item())
            totals["amount_loss"] += float(amount_loss.detach().item())
            totals["raw_loss"] += float(raw_loss.detach().item())
            totals["log_loss"] += float(log_loss.detach().item())
            batch_count += 1

        averages = {key: value / max(batch_count, 1) for key, value in totals.items()}
        metrics = evaluate_latent_diffusion(
            diffusion_model,
            frozen_backbone,
            val_loader,
            device=device,
            amp_enabled=amp_enabled,
            wet_threshold=float(config.get("data", {}).get("wet_threshold", 0.1)),
            prior_use_hr_topography=prior_use_hr_topography,
            guidance_scale=guidance_scale,
            sampling_steps=sampling_steps,
            sampling_seed=sampling_seed,
            jja_slice=slice(config["split"]["jja_start"], config["split"]["jja_stop"]),
        )

        row = _row_with_defaults(epoch, phase="latent_diffusion")
        row.update(
            {
                "train_generator_loss": averages["total_loss"],
                "train_diffusion_loss": averages["diffusion_loss"],
                "train_x0_loss": averages["x0_loss"],
                "train_reconstruction_loss": averages["reconstruction_loss"],
                "train_occurrence_loss": averages["occurrence_loss"],
                "train_amount_loss": averages["amount_loss"],
                "train_raw_loss": averages["raw_loss"],
                "train_log_loss": averages["log_loss"],
                "val_full_rmse": metrics["full"]["rmse"],
                "val_jja_rmse": metrics["jja"]["rmse"],
                "val_full_wet_fraction_bias": metrics["full"]["wet_fraction_bias"],
                "val_jja_wet_fraction_bias": metrics["jja"]["wet_fraction_bias"],
                "val_full_occurrence_f1": metrics["full"]["occurrence_f1"],
                "val_jja_occurrence_f1": metrics["jja"]["occurrence_f1"],
                "val_full_latent_mean_error": metrics["full"]["latent_mean_error"],
                "val_jja_latent_mean_error": metrics["jja"]["latent_mean_error"],
                "val_full_latent_mean_error_scaled": metrics["full"]["latent_mean_error_scaled"],
                "val_jja_latent_mean_error_scaled": metrics["jja"]["latent_mean_error_scaled"],
                "val_full_posterior_decode_rmse": metrics["full"]["posterior_decode_rmse"],
                "val_jja_posterior_decode_rmse": metrics["jja"]["posterior_decode_rmse"],
            }
        )
        history.append(row)
        save_metrics_csv(history, run_dirs["run"] / "metrics.csv")
        save_metric_plot(history, run_dirs["run"] / "metrics.png")
        _save_preview(metrics, run_dirs["run"] / "preview" / f"epoch_{epoch:03d}.npz")

        checkpoint_metrics = {
            "val_full_rmse": metrics["full"]["rmse"],
            "val_jja_rmse": metrics["jja"]["rmse"],
            "val_full_latent_mean_error_scaled": metrics["full"]["latent_mean_error_scaled"],
            "val_jja_latent_mean_error_scaled": metrics["jja"]["latent_mean_error_scaled"],
        }

        save_checkpoint(
            run_dirs["models"] / "last.pt",
            generator=diffusion_model,
            critic=None,
            optimizer_g=optimizer,
            optimizer_c=None,
            epoch=epoch,
            metrics=checkpoint_metrics,
            config=config,
            normalization_stats=stats.to_dict(),
            extras={"latent_scaling": latent_scaling},
        )

        improved = False
        if metrics["full"]["rmse"] < best_full_rmse:
            best_full_rmse = metrics["full"]["rmse"]
            save_checkpoint(
                run_dirs["models"] / "best_full1998_rmse.pt",
                generator=diffusion_model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats=stats.to_dict(),
                extras={"latent_scaling": latent_scaling},
            )
            improved = True
        if metrics["jja"]["rmse"] < best_jja_rmse:
            best_jja_rmse = metrics["jja"]["rmse"]
            save_checkpoint(
                run_dirs["models"] / "best_jja_rmse.pt",
                generator=diffusion_model,
                critic=None,
                optimizer_g=optimizer,
                optimizer_c=None,
                epoch=epoch,
                metrics=checkpoint_metrics,
                config=config,
                normalization_stats=stats.to_dict(),
                extras={"latent_scaling": latent_scaling},
            )
            improved = True

        summary = {
            "epoch": epoch,
            "best_full_rmse": best_full_rmse,
            "best_jja_rmse": best_jja_rmse,
            "latent_scaling": latent_scaling,
            "latest": row,
        }
        save_json(run_dirs["run"] / "summary.json", summary)
        print(json.dumps(summary, indent=2))

        if improved:
            bad_epochs = 0
        else:
            bad_epochs += 1
            if patience is not None and bad_epochs >= patience:
                print(f"Early stopping after {epoch + 1} epochs without JJA RMSE improvement")
                break


if __name__ == "__main__":
    main()
