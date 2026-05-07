from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from geosciai2026.data.rain_observables import (
    RainObservableStats,
    compute_rain_observables,
    normalize_rain_observables,
    observable_stats_from_any,
)


@dataclass(slots=True)
class KLScheduleState:
    weight: float
    capacity_target: float


def _masked_huber(
    prediction: torch.Tensor,
    target: torch.Tensor,
    wet_target: torch.Tensor,
) -> torch.Tensor:
    mask = wet_target > 0.5
    if not bool(mask.any()):
        return prediction.sum() * 0.0
    return F.smooth_l1_loss(prediction[mask], target[mask])


def _masked_l1(
    prediction: torch.Tensor,
    target: torch.Tensor,
    wet_target: torch.Tensor,
) -> torch.Tensor:
    mask = wet_target > 0.5
    if not bool(mask.any()):
        return prediction.sum() * 0.0
    return torch.mean(torch.abs(prediction[mask] - target[mask]))


def _occurrence_focal_bce(
    logits: torch.Tensor,
    target: torch.Tensor,
    *,
    positive_weight: float,
    gamma: float,
) -> torch.Tensor:
    pos_weight = torch.tensor([positive_weight], device=logits.device, dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(
        logits,
        target,
        pos_weight=pos_weight,
        reduction="none",
    )
    prob = torch.sigmoid(logits)
    pt = torch.where(target > 0.5, prob, 1.0 - prob)
    return torch.mean(((1.0 - pt) ** gamma) * bce)


class PrecipBetaVAELoss:
    def __init__(
        self,
        *,
        occurrence_positive_weight: float,
        loss_weights: dict[str, float],
        use_kl: bool,
        kl_mode: str = "beta",
        beta: float = 1.0e-4,
        beta_warmup_epochs: int = 0,
        capacity_max: float = 25.0,
        capacity_warmup_epochs: int = 20,
        capacity_gamma: float = 25.0,
        occurrence_loss_type: str = "bce",
        focal_gamma: float = 2.0,
        amount_loss_type: str = "huber",
        observable_stats: RainObservableStats | dict[str, object] | None = None,
        observable_loss_weight: float = 0.0,
        observable_loss_type: str = "smooth_l1",
    ) -> None:
        if kl_mode not in {"beta", "capacity"}:
            raise ValueError(f"Unsupported kl_mode: {kl_mode}")
        if occurrence_loss_type not in {"bce", "focal_bce"}:
            raise ValueError(f"Unsupported occurrence_loss_type: {occurrence_loss_type}")
        if amount_loss_type not in {"huber", "l1"}:
            raise ValueError(f"Unsupported amount_loss_type: {amount_loss_type}")
        if observable_loss_type not in {"smooth_l1", "mse"}:
            raise ValueError(f"Unsupported observable_loss_type: {observable_loss_type}")

        self.occurrence_positive_weight = float(occurrence_positive_weight)
        self.loss_weights = {key: float(value) for key, value in loss_weights.items()}
        self.use_kl = bool(use_kl)
        self.kl_mode = kl_mode
        self.beta = float(beta)
        self.beta_warmup_epochs = int(beta_warmup_epochs)
        self.capacity_max = float(capacity_max)
        self.capacity_warmup_epochs = int(capacity_warmup_epochs)
        self.capacity_gamma = float(capacity_gamma)
        self.occurrence_loss_type = occurrence_loss_type
        self.focal_gamma = float(focal_gamma)
        self.amount_loss_type = amount_loss_type
        self.observable_stats = (
            None if observable_stats is None else observable_stats_from_any(observable_stats)
        )
        self.observable_loss_weight = float(observable_loss_weight)
        self.observable_loss_type = observable_loss_type

    def _occurrence_loss(self, logits: torch.Tensor, wet_target: torch.Tensor) -> torch.Tensor:
        if self.occurrence_loss_type == "focal_bce":
            return _occurrence_focal_bce(
                logits,
                wet_target,
                positive_weight=self.occurrence_positive_weight,
                gamma=self.focal_gamma,
            )
        pos_weight = torch.tensor(
            [self.occurrence_positive_weight],
            device=logits.device,
            dtype=logits.dtype,
        )
        return F.binary_cross_entropy_with_logits(logits, wet_target, pos_weight=pos_weight)

    def _amount_loss(
        self,
        prediction_log: torch.Tensor,
        target_log: torch.Tensor,
        wet_target: torch.Tensor,
    ) -> torch.Tensor:
        if self.amount_loss_type == "l1":
            return _masked_l1(prediction_log, target_log, wet_target)
        return _masked_huber(prediction_log, target_log, wet_target)

    def _kl_divergence(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        return kl.sum(dim=(1, 2, 3)).mean()

    def _observable_loss(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        zero: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.observable_stats is None
            or self.observable_loss_weight <= 0.0
            or "observable_pred_norm" not in output
        ):
            return zero
        target = compute_rain_observables(
            batch["x_hr_rain"],
            wet_threshold=self.observable_stats.wet_threshold,
            dry_mass_threshold=self.observable_stats.dry_mass_threshold,
        )
        target_norm = normalize_rain_observables(target, self.observable_stats)
        if self.observable_loss_type == "mse":
            return F.mse_loss(output["observable_pred_norm"], target_norm)
        return F.smooth_l1_loss(output["observable_pred_norm"], target_norm)

    def _kl_schedule(self, *, epoch: int) -> KLScheduleState:
        if not self.use_kl:
            return KLScheduleState(weight=0.0, capacity_target=0.0)
        if self.kl_mode == "beta":
            if self.beta_warmup_epochs <= 0:
                return KLScheduleState(weight=self.beta, capacity_target=0.0)
            progress = min(max(epoch + 1, 0), self.beta_warmup_epochs) / self.beta_warmup_epochs
            return KLScheduleState(weight=self.beta * progress, capacity_target=0.0)

        if self.capacity_warmup_epochs <= 0:
            capacity = self.capacity_max
        else:
            progress = (
                min(max(epoch + 1, 0), self.capacity_warmup_epochs) / self.capacity_warmup_epochs
            )
            capacity = self.capacity_max * progress
        return KLScheduleState(weight=self.capacity_gamma, capacity_target=capacity)

    def __call__(
        self,
        output: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
        *,
        epoch: int,
    ) -> dict[str, torch.Tensor]:
        occurrence_loss = self._occurrence_loss(output["occurrence_logits"], batch["wet_target"])
        amount_loss = self._amount_loss(
            output["amount_log"],
            batch["amount_target_log"],
            batch["wet_target"],
        )
        raw_loss = torch.mean((output["rain_recon"] - batch["x_hr_rain"]) ** 2)
        log_loss = torch.mean((torch.log1p(output["rain_recon"]) - batch["amount_target_log"]) ** 2)

        zero = raw_loss * 0.0
        observable_loss = self._observable_loss(output, batch, zero)
        schedule = self._kl_schedule(epoch=epoch)
        kl = zero
        kl_penalty = zero
        if self.use_kl:
            kl = self._kl_divergence(output["mu"], output["logvar"])
            if self.kl_mode == "beta":
                kl_penalty = kl * schedule.weight
            else:
                target = torch.tensor(schedule.capacity_target, device=kl.device, dtype=kl.dtype)
                kl_penalty = schedule.weight * torch.abs(kl - target)

        total = raw_loss * self.loss_weights.get("raw", 1.0)
        total = total + log_loss * self.loss_weights.get("log", 0.0)
        total = total + occurrence_loss * self.loss_weights.get("occurrence", 0.0)
        total = total + amount_loss * self.loss_weights.get("amount", 0.0)
        total = total + kl_penalty
        total = total + observable_loss * self.observable_loss_weight

        return {
            "total_loss": total,
            "occurrence_loss": occurrence_loss,
            "amount_loss": amount_loss,
            "raw_loss": raw_loss,
            "log_loss": log_loss,
            "observable_loss": observable_loss,
            "kl_loss": kl,
            "kl_penalty": kl_penalty,
            "kl_weight": torch.tensor(schedule.weight, device=total.device, dtype=total.dtype),
            "capacity_target": torch.tensor(
                schedule.capacity_target,
                device=total.device,
                dtype=total.dtype,
            ),
        }
