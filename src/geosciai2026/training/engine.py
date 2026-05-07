from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_

from geosciai2026.data.constants import JJA_1998_SLICE
from geosciai2026.eval.metrics import rmse_from_sum_and_count

from .losses import (
    gradient_penalty,
    log_content_loss,
    masked_amount_loss,
    occurrence_bce_loss,
    raw_content_loss,
)


def count_parameters(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def _amp_enabled(device: torch.device, enabled: bool) -> bool:
    return bool(enabled and device.type == "cuda")


def _autocast_context(device: torch.device, enabled: bool):
    if _amp_enabled(device, enabled):
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return nullcontext()


def make_grad_scaler(device: torch.device, enabled: bool) -> torch.amp.GradScaler:
    return torch.amp.GradScaler("cuda", enabled=_amp_enabled(device, enabled))


def move_batch_to_device(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def sample_noise(
    batch_size: int,
    noise_channels: int,
    spatial_shape: tuple[int, int],
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    if noise_channels <= 0:
        return None
    return torch.randn(batch_size, noise_channels, *spatial_shape, device=device, dtype=dtype)


def unpack_generator_output(
    output: dict[str, torch.Tensor] | torch.Tensor,
) -> dict[str, torch.Tensor]:
    if isinstance(output, dict):
        return output
    return {"rain": output}


def predict_ensemble_outputs(
    generator,
    x_lr: torch.Tensor,
    z_hr: torch.Tensor,
    *,
    ensemble_size: int,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, torch.Tensor]:
    collected: dict[str, list[torch.Tensor]] = {}
    passes = max(int(ensemble_size), 1)
    with torch.no_grad():
        with _autocast_context(device, amp_enabled):
            for _ in range(passes):
                noise = sample_noise(
                    x_lr.size(0),
                    getattr(generator, "noise_channels", 0),
                    (x_lr.size(-2), x_lr.size(-1)),
                    device=device,
                    dtype=x_lr.dtype,
                )
                output = unpack_generator_output(generator(x_lr, z_hr, noise=noise))
                for key, value in output.items():
                    collected.setdefault(key, []).append(value)
    return {key: torch.stack(values, dim=0).mean(dim=0) for key, values in collected.items()}


def predict_ensemble_mean(
    generator,
    x_lr: torch.Tensor,
    z_hr: torch.Tensor,
    *,
    ensemble_size: int,
    device: torch.device,
    amp_enabled: bool,
) -> torch.Tensor:
    return predict_ensemble_outputs(
        generator,
        x_lr,
        z_hr,
        ensemble_size=ensemble_size,
        device=device,
        amp_enabled=amp_enabled,
    )["rain"]


def _compute_content_losses(
    output: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    *,
    occurrence_pos_weight: float,
    amount_loss_type: str,
    field_loss_type: str = "mse",
) -> dict[str, torch.Tensor]:
    losses: dict[str, torch.Tensor] = {}
    losses["raw_loss"] = raw_content_loss(
        output["rain"],
        batch["y_hr"],
        loss_type=field_loss_type,
    )
    losses["log_loss"] = log_content_loss(
        output["rain"],
        batch["y_hr"],
        loss_type="mse",
    )

    zero = losses["raw_loss"] * 0.0
    losses["occurrence_loss"] = zero
    losses["amount_loss"] = zero

    if "occurrence_logits" in output and "wet_target" in batch:
        losses["occurrence_loss"] = occurrence_bce_loss(
            output["occurrence_logits"],
            batch["wet_target"],
            positive_weight=occurrence_pos_weight,
        )
    if "amount_log" in output and "amount_target_log" in batch and "wet_target" in batch:
        losses["amount_loss"] = masked_amount_loss(
            output["amount_log"],
            batch["amount_target_log"],
            batch["wet_target"],
            loss_type=amount_loss_type,
        )
    return losses


def _compose_total_loss(
    losses: dict[str, torch.Tensor],
    loss_weights: dict[str, float],
) -> torch.Tensor:
    total = losses["raw_loss"] * loss_weights.get("raw", 1.0)
    total = total + losses["log_loss"] * loss_weights.get("log", 0.0)
    total = total + losses["occurrence_loss"] * loss_weights.get("occurrence", 0.0)
    total = total + losses["amount_loss"] * loss_weights.get("amount", 0.0)
    if "adversarial_loss" in losses:
        total = total + losses["adversarial_loss"] * loss_weights.get("adversarial", 1.0)
    return total


def _backward_step(
    loss: torch.Tensor,
    optimizer,
    scaler: torch.amp.GradScaler,
    *,
    parameters,
    gradient_clip_norm: float | None,
) -> None:
    if scaler.is_enabled():
        scaler.scale(loss).backward()
        if gradient_clip_norm is not None:
            scaler.unscale_(optimizer)
            clip_grad_norm_(parameters, gradient_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        return

    loss.backward()
    if gradient_clip_norm is not None:
        clip_grad_norm_(parameters, gradient_clip_norm)
    optimizer.step()


def run_content_pretrain_epoch(
    generator,
    loader,
    optimizer,
    *,
    device: torch.device,
    amp_enabled: bool,
    loss_weights: dict[str, float],
    occurrence_pos_weight: float,
    amount_loss_type: str,
    scaler: torch.amp.GradScaler | None = None,
    gradient_clip_norm: float | None = None,
    field_loss_type: str = "mse",
) -> dict[str, float]:
    generator.train()
    scaler = scaler or make_grad_scaler(device, amp_enabled)
    totals = {
        "generator_loss": 0.0,
        "raw_loss": 0.0,
        "log_loss": 0.0,
        "occurrence_loss": 0.0,
        "amount_loss": 0.0,
    }
    batch_count = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, amp_enabled):
            output = unpack_generator_output(generator(batch["x_lr"], batch["z_hr"], noise=None))
            losses = _compute_content_losses(
                output,
                batch,
                occurrence_pos_weight=occurrence_pos_weight,
                amount_loss_type=amount_loss_type,
                field_loss_type=field_loss_type,
            )
            total_loss = _compose_total_loss(losses, loss_weights)

        _backward_step(
            total_loss,
            optimizer,
            scaler,
            parameters=generator.parameters(),
            gradient_clip_norm=gradient_clip_norm,
        )

        totals["generator_loss"] += float(total_loss.detach().item())
        for key in ("raw_loss", "log_loss", "occurrence_loss", "amount_loss"):
            totals[key] += float(losses[key].detach().item())
        batch_count += 1

    return {key: value / max(batch_count, 1) for key, value in totals.items()}


def run_warm_start_epoch(*args: Any, **kwargs: Any) -> dict[str, float]:
    return run_content_pretrain_epoch(*args, **kwargs)


def run_deterministic_epoch(*args: Any, **kwargs: Any) -> dict[str, float]:
    return run_content_pretrain_epoch(*args, **kwargs)


def run_gan_epoch(
    generator,
    critic,
    loader,
    optimizer_g,
    optimizer_c,
    *,
    device: torch.device,
    amp_enabled: bool,
    gradient_penalty_weight: float,
    critic_steps: int,
    train_ensemble_size: int,
    loss_weights: dict[str, float],
    occurrence_pos_weight: float,
    amount_loss_type: str,
    scaler_g: torch.amp.GradScaler | None = None,
    scaler_c: torch.amp.GradScaler | None = None,
    gradient_clip_norm_g: float | None = None,
    gradient_clip_norm_c: float | None = None,
    field_loss_type: str = "mse",
) -> dict[str, float]:
    generator.train()
    critic.train()
    scaler_g = scaler_g or make_grad_scaler(device, amp_enabled)
    scaler_c = scaler_c or make_grad_scaler(device, amp_enabled)

    totals = {
        "generator_loss": 0.0,
        "critic_loss": 0.0,
        "gradient_penalty": 0.0,
        "adversarial_loss": 0.0,
        "raw_loss": 0.0,
        "log_loss": 0.0,
        "occurrence_loss": 0.0,
        "amount_loss": 0.0,
    }
    batch_count = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)

        for _ in range(critic_steps):
            optimizer_c.zero_grad(set_to_none=True)
            noise = sample_noise(
                batch["x_lr"].size(0),
                getattr(generator, "noise_channels", 0),
                (batch["x_lr"].size(-2), batch["x_lr"].size(-1)),
                device=device,
                dtype=batch["x_lr"].dtype,
            )
            with _autocast_context(device, amp_enabled):
                fake_output = unpack_generator_output(
                    generator(batch["x_lr"], batch["z_hr"], noise=noise)
                )
                fake_rain = fake_output["rain"].detach()
                fake_occ = fake_output.get("occ_prob")
                if fake_occ is not None:
                    fake_occ = fake_occ.detach()
                real_occ = batch.get("wet_target")
                critic_real = critic(
                    batch["y_hr"],
                    batch["x_lr"],
                    batch["z_hr"],
                    candidate_occ_prob=real_occ,
                ).mean()
                critic_fake = critic(
                    fake_rain,
                    batch["x_lr"],
                    batch["z_hr"],
                    candidate_occ_prob=fake_occ,
                ).mean()
                wasserstein = critic_fake - critic_real
            gp = gradient_penalty(
                critic,
                batch["y_hr"],
                fake_rain,
                batch["x_lr"],
                batch["z_hr"],
                real_occ_prob=real_occ,
                fake_occ_prob=fake_occ,
            )
            critic_loss = wasserstein + gradient_penalty_weight * gp
            _backward_step(
                critic_loss,
                optimizer_c,
                scaler_c,
                parameters=critic.parameters(),
                gradient_clip_norm=gradient_clip_norm_c,
            )

        optimizer_g.zero_grad(set_to_none=True)
        with _autocast_context(device, amp_enabled):
            sample_outputs: list[dict[str, torch.Tensor]] = []
            critic_scores: list[torch.Tensor] = []
            for _ in range(train_ensemble_size):
                noise = sample_noise(
                    batch["x_lr"].size(0),
                    getattr(generator, "noise_channels", 0),
                    (batch["x_lr"].size(-2), batch["x_lr"].size(-1)),
                    device=device,
                    dtype=batch["x_lr"].dtype,
                )
                output = unpack_generator_output(
                    generator(batch["x_lr"], batch["z_hr"], noise=noise)
                )
                sample_outputs.append(output)
                critic_scores.append(
                    critic(
                        output["rain"],
                        batch["x_lr"],
                        batch["z_hr"],
                        candidate_occ_prob=output.get("occ_prob"),
                    )
                )

            mean_rain = torch.stack([output["rain"] for output in sample_outputs], dim=0).mean(
                dim=0
            )
            content_output = dict(sample_outputs[0])
            content_output["rain"] = mean_rain
            losses = _compute_content_losses(
                content_output,
                batch,
                occurrence_pos_weight=occurrence_pos_weight,
                amount_loss_type=amount_loss_type,
                field_loss_type=field_loss_type,
            )
            losses["adversarial_loss"] = -torch.stack(critic_scores, dim=0).mean()
            generator_loss = _compose_total_loss(losses, loss_weights)

        _backward_step(
            generator_loss,
            optimizer_g,
            scaler_g,
            parameters=generator.parameters(),
            gradient_clip_norm=gradient_clip_norm_g,
        )

        totals["generator_loss"] += float(generator_loss.detach().item())
        totals["critic_loss"] += float(critic_loss.detach().item())
        totals["gradient_penalty"] += float(gp.detach().item())
        for key in ("adversarial_loss", "raw_loss", "log_loss", "occurrence_loss", "amount_loss"):
            totals[key] += float(losses[key].detach().item())
        batch_count += 1

    return {key: value / max(batch_count, 1) for key, value in totals.items()}


def evaluate_generator(
    generator,
    loader,
    *,
    device: torch.device,
    amp_enabled: bool,
    ensemble_size: int,
    jja_slice: slice = JJA_1998_SLICE,
) -> dict[str, float]:
    generator.eval()
    full_sse = 0.0
    full_count = 0
    jja_sse = 0.0
    jja_count = 0

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        mean_prediction = predict_ensemble_mean(
            generator,
            batch["x_lr"],
            batch["z_hr"],
            ensemble_size=ensemble_size,
            device=device,
            amp_enabled=amp_enabled,
        )
        squared_error = (mean_prediction - batch["y_hr"]) ** 2
        full_sse += float(squared_error.sum().item())
        full_count += int(squared_error.numel())

        jja_mask = (
            (batch["year"] == 1998)
            & (batch["timestep"] >= jja_slice.start)
            & (batch["timestep"] < jja_slice.stop)
        )
        if bool(jja_mask.any()):
            jja_error = squared_error[jja_mask]
            jja_sse += float(jja_error.sum().item())
            jja_count += int(jja_error.numel())

    return {
        "full_rmse": rmse_from_sum_and_count(full_sse, full_count),
        "jja_rmse": rmse_from_sum_and_count(jja_sse, jja_count) if jja_count > 0 else float("nan"),
        "full_count": float(full_count),
        "jja_count": float(jja_count),
    }
