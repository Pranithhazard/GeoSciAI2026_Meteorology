from __future__ import annotations

import torch
import torch.nn.functional as F

from .losses import (
    log_content_loss,
    masked_amount_loss,
    occurrence_bce_loss,
    raw_content_loss,
)


def diagonal_gaussian_kl(
    mu_q: torch.Tensor,
    logvar_q: torch.Tensor,
    mu_p: torch.Tensor,
    logvar_p: torch.Tensor,
) -> torch.Tensor:
    var_q = torch.exp(logvar_q)
    var_p = torch.exp(logvar_p)
    kl = 0.5 * (logvar_p - logvar_q + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0)
    return kl.sum(dim=(1, 2, 3)).mean()


def latent_alignment_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    loss_type: str,
) -> torch.Tensor:
    if loss_type == "l1":
        return torch.mean(torch.abs(prediction - target))
    if loss_type != "huber":
        raise ValueError(f"Unsupported latent loss type: {loss_type}")
    return F.smooth_l1_loss(prediction, target)


class LatentPriorLoss:
    def __init__(
        self,
        *,
        prior_variant: str,
        occurrence_positive_weight: float,
        loss_weights: dict[str, float],
        latent_loss_type: str = "huber",
        amount_loss_type: str = "huber",
        field_loss_type: str = "mse",
    ) -> None:
        if prior_variant not in {"deterministic", "gaussian"}:
            raise ValueError(f"Unsupported prior_variant: {prior_variant}")
        self.prior_variant = prior_variant
        self.occurrence_positive_weight = float(occurrence_positive_weight)
        self.loss_weights = {key: float(value) for key, value in loss_weights.items()}
        self.latent_loss_type = latent_loss_type
        self.amount_loss_type = amount_loss_type
        self.field_loss_type = field_loss_type

    def __call__(
        self,
        prior_output: dict[str, torch.Tensor],
        posterior_target: dict[str, torch.Tensor],
        decoded_output: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        raw_loss = raw_content_loss(
            decoded_output["rain_recon"],
            batch["y_hr"],
            loss_type=self.field_loss_type,
        )
        log_loss = log_content_loss(
            decoded_output["rain_recon"],
            batch["y_hr"],
            loss_type="mse",
        )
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

        zero = raw_loss * 0.0
        latent_loss = zero
        latent_kl_loss = zero
        latent_mean_loss = zero

        if self.prior_variant == "deterministic":
            latent_loss = latent_alignment_loss(
                prior_output["z_hat"],
                posterior_target["mu_q"],
                loss_type=self.latent_loss_type,
            )
        else:
            latent_kl_loss = diagonal_gaussian_kl(
                posterior_target["mu_q"],
                posterior_target["logvar_q"],
                prior_output["mu_p"],
                prior_output["logvar_p"],
            )
            latent_mean_loss = latent_alignment_loss(
                prior_output["mu_p"],
                posterior_target["mu_q"],
                loss_type=self.latent_loss_type,
            )

        total = latent_loss * self.loss_weights.get("latent", 0.0)
        total = total + latent_kl_loss * self.loss_weights.get("latent_kl", 0.0)
        total = total + latent_mean_loss * self.loss_weights.get("latent_mean", 0.0)
        total = total + occurrence_loss * self.loss_weights.get("occurrence", 0.0)
        total = total + amount_loss * self.loss_weights.get("amount", 0.0)
        total = total + raw_loss * self.loss_weights.get("raw", 1.0)
        total = total + log_loss * self.loss_weights.get("log", 0.0)

        return {
            "total_loss": total,
            "latent_loss": latent_loss,
            "latent_kl_loss": latent_kl_loss,
            "latent_mean_loss": latent_mean_loss,
            "occurrence_loss": occurrence_loss,
            "amount_loss": amount_loss,
            "raw_loss": raw_loss,
            "log_loss": log_loss,
        }
