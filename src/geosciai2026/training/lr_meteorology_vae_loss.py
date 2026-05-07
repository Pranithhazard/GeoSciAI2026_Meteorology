from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(slots=True)
class KLScheduleState:
    weight: float
    capacity_target: float


class LRMeteorologyVAELoss:
    def __init__(
        self,
        *,
        reconstruction_loss: str = "smooth_l1",
        reconstruction_weight: float = 1.0,
        use_kl: bool = True,
        kl_mode: str = "beta",
        beta: float = 1.0e-2,
        beta_warmup_epochs: int = 20,
        capacity_max: float = 25.0,
        capacity_warmup_epochs: int = 20,
        capacity_gamma: float = 25.0,
    ) -> None:
        if reconstruction_loss not in {"smooth_l1", "mse"}:
            raise ValueError(f"Unsupported reconstruction_loss: {reconstruction_loss}")
        if kl_mode not in {"beta", "capacity"}:
            raise ValueError(f"Unsupported kl_mode: {kl_mode}")
        self.reconstruction_loss = reconstruction_loss
        self.reconstruction_weight = float(reconstruction_weight)
        self.use_kl = bool(use_kl)
        self.kl_mode = kl_mode
        self.beta = float(beta)
        self.beta_warmup_epochs = int(beta_warmup_epochs)
        self.capacity_max = float(capacity_max)
        self.capacity_warmup_epochs = int(capacity_warmup_epochs)
        self.capacity_gamma = float(capacity_gamma)

    def _reconstruction_loss(self, prediction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.reconstruction_loss == "mse":
            return F.mse_loss(prediction, target)
        return F.smooth_l1_loss(prediction, target)

    def _kl_divergence(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        kl = -0.5 * (1.0 + logvar - mu.pow(2) - logvar.exp())
        return kl.sum(dim=(1, 2, 3)).mean()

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
        recon_loss = self._reconstruction_loss(output["reconstruction"], batch["x_lr_met"])
        mse_loss = F.mse_loss(output["reconstruction"], batch["x_lr_met"])
        zero = recon_loss * 0.0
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

        total = recon_loss * self.reconstruction_weight + kl_penalty
        return {
            "total_loss": total,
            "reconstruction_loss": recon_loss,
            "mse_loss": mse_loss,
            "kl_loss": kl,
            "kl_penalty": kl_penalty,
            "kl_weight": torch.tensor(schedule.weight, device=total.device, dtype=total.dtype),
            "capacity_target": torch.tensor(
                schedule.capacity_target,
                device=total.device,
                dtype=total.dtype,
            ),
        }
