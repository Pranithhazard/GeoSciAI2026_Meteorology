from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import autograd


def raw_content_loss(
    prediction: torch.Tensor, target: torch.Tensor, *, loss_type: str = "mse"
) -> torch.Tensor:
    if loss_type == "huber":
        return F.smooth_l1_loss(prediction, target)
    return torch.mean((prediction - target) ** 2)


def log_content_loss(
    prediction: torch.Tensor, target: torch.Tensor, *, loss_type: str = "mse"
) -> torch.Tensor:
    pred_log = torch.log1p(prediction)
    target_log = torch.log1p(target)
    if loss_type == "huber":
        return F.smooth_l1_loss(pred_log, target_log)
    return torch.mean((pred_log - target_log) ** 2)


def occurrence_bce_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    positive_weight: float,
) -> torch.Tensor:
    pos_weight = torch.tensor([positive_weight], device=logits.device, dtype=logits.dtype)
    return F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)


def masked_amount_loss(
    prediction_log: torch.Tensor,
    target_log: torch.Tensor,
    wet_target: torch.Tensor,
    *,
    loss_type: str = "l1",
) -> torch.Tensor:
    mask = wet_target > 0.5
    if not bool(mask.any()):
        return prediction_log.sum() * 0.0

    prediction_values = prediction_log[mask]
    target_values = target_log[mask]
    if loss_type == "l2":
        return torch.mean((prediction_values - target_values) ** 2)
    if loss_type == "huber":
        return F.smooth_l1_loss(prediction_values, target_values)
    if loss_type != "l1":
        raise ValueError(f"Unsupported amount loss type: {loss_type}")
    return torch.mean(torch.abs(prediction_values - target_values))


def gradient_penalty(
    critic,
    real_rain: torch.Tensor,
    fake_rain: torch.Tensor,
    x_lr: torch.Tensor,
    z_hr: torch.Tensor,
    *,
    real_occ_prob: torch.Tensor | None = None,
    fake_occ_prob: torch.Tensor | None = None,
) -> torch.Tensor:
    alpha = torch.rand(real_rain.size(0), 1, 1, 1, device=real_rain.device, dtype=real_rain.dtype)
    interpolated_rain = (alpha * real_rain + (1.0 - alpha) * fake_rain).requires_grad_(True)

    interpolated_occ = None
    grad_inputs: list[torch.Tensor] = [interpolated_rain]
    if real_occ_prob is not None and fake_occ_prob is not None:
        interpolated_occ = (alpha * real_occ_prob + (1.0 - alpha) * fake_occ_prob).requires_grad_(
            True
        )
        grad_inputs.append(interpolated_occ)

    scores = critic(interpolated_rain, x_lr, z_hr, candidate_occ_prob=interpolated_occ)
    gradients = autograd.grad(
        outputs=scores.sum(),
        inputs=grad_inputs,
        create_graph=True,
        retain_graph=True,
        only_inputs=True,
    )
    flat_grads = [grad.reshape(grad.size(0), -1) for grad in gradients]
    merged = torch.cat(flat_grads, dim=1)
    return ((merged.norm(2, dim=1) - 1.0) ** 2).mean()
