from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from geosciai2026.models.latent_downscaler import SameGridResBlock
from geosciai2026.training.latent_diffusion_utils import (
    GaussianDiffusionSchedule,
    make_ddim_timesteps,
)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t = t.float().view(-1)
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        emb = t[:, None] * freqs[None]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=1)
        if emb.shape[1] < self.dim:
            emb = torch.nn.functional.pad(emb, (0, self.dim - emb.shape[1]))
        return emb


class ConditionalA5Denoiser(nn.Module):
    """Tiny same-grid denoiser/drift model for 1x10x10 A5 rain latents."""

    def __init__(
        self,
        *,
        condition_channels: int,
        latent_channels: int = 1,
        base_channels: int = 64,
        num_blocks: int = 4,
        time_embed_dim: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.condition_channels = int(condition_channels)
        self.latent_channels = int(latent_channels)
        self.time = nn.Sequential(
            SinusoidalTimeEmbedding(int(time_embed_dim)),
            nn.Linear(int(time_embed_dim), int(base_channels)),
            nn.SiLU(),
            nn.Linear(int(base_channels), int(base_channels)),
        )
        self.in_conv = nn.Conv2d(
            self.latent_channels + self.condition_channels,
            int(base_channels),
            kernel_size=3,
            padding=1,
        )
        self.blocks = nn.ModuleList(
            [
                SameGridResBlock(int(base_channels), dropout=float(dropout))
                for _ in range(num_blocks)
            ]
        )
        groups = 8 if int(base_channels) % 8 == 0 else 1
        self.out = nn.Sequential(
            nn.GroupNorm(groups, int(base_channels)),
            nn.SiLU(),
            nn.Conv2d(int(base_channels), self.latent_channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        latent: torch.Tensor,
        condition: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        if latent.ndim != 4 or condition.ndim != 4:
            raise ValueError("Expected latent and condition to have shape (B, C, H, W)")
        h = self.in_conv(torch.cat([latent, condition], dim=1))
        temb = self.time(time).view(latent.shape[0], -1, 1, 1)
        h = h + temb
        for block in self.blocks:
            h = block(h)
        return self.out(h)


class A5LatentDDPM(nn.Module):
    def __init__(
        self,
        denoiser: ConditionalA5Denoiser,
        *,
        num_train_timesteps: int,
        beta_schedule: str = "cosine",
        linear_start: float = 1.0e-4,
        linear_end: float = 2.0e-2,
    ) -> None:
        super().__init__()
        self.denoiser = denoiser
        self.schedule = GaussianDiffusionSchedule(
            num_train_timesteps=int(num_train_timesteps),
            beta_schedule=str(beta_schedule),
            linear_start=float(linear_start),
            linear_end=float(linear_end),
        )

    def forward(self, target: torch.Tensor, condition: torch.Tensor) -> dict[str, torch.Tensor]:
        batch = target.shape[0]
        timesteps = torch.randint(
            0,
            self.schedule.num_train_timesteps,
            (batch,),
            device=target.device,
            dtype=torch.long,
        )
        noise = torch.randn_like(target)
        noisy = self.schedule.q_sample(target, timesteps, noise)
        eps_hat = self.denoiser(noisy, condition, timesteps.float())
        loss = torch.mean((eps_hat - noise) ** 2)
        return {"loss": loss, "eps_loss": loss}

    @torch.no_grad()
    def sample(
        self,
        condition: torch.Tensor,
        *,
        sampling_steps: int,
        sampler: str = "ddim",
        eta: float = 0.0,
        x0_clip: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        shape = (
            condition.shape[0],
            self.denoiser.latent_channels,
            condition.shape[-2],
            condition.shape[-1],
        )
        z = torch.randn(shape, device=condition.device, dtype=condition.dtype, generator=generator)
        sampler = str(sampler).lower()
        if sampler == "ddim":
            steps = list(
                reversed(
                    make_ddim_timesteps(self.schedule.num_train_timesteps, sampling_steps)
                )
            )
            for index, timestep in enumerate(steps):
                prev_timestep = steps[index + 1] if index + 1 < len(steps) else -1
                t = torch.full(
                    (condition.shape[0],),
                    int(timestep),
                    device=condition.device,
                    dtype=torch.long,
                )
                prev = torch.full(
                    (condition.shape[0],),
                    int(prev_timestep),
                    device=condition.device,
                    dtype=torch.long,
                )
                eps_hat = self.denoiser(z, condition, t.float())
                z = self.schedule.ddim_step(
                    x_t=z,
                    eps_hat=eps_hat,
                    timesteps=t,
                    prev_timesteps=prev,
                    eta=float(eta),
                    x0_clip=x0_clip,
                    generator=generator,
                )
            return z
        if sampler == "ddpm":
            step_values = list(
                reversed(
                    make_ddim_timesteps(self.schedule.num_train_timesteps, sampling_steps)
                )
            )
            for timestep in step_values:
                t = torch.full(
                    (condition.shape[0],),
                    int(timestep),
                    device=condition.device,
                    dtype=torch.long,
                )
                eps_hat = self.denoiser(z, condition, t.float())
                z = self.schedule.ddpm_step(
                    x_t=z,
                    eps_hat=eps_hat,
                    timesteps=t,
                    x0_clip=x0_clip,
                    generator=generator,
                )
            return z
        raise ValueError(f"Unsupported sampler: {sampler}")


class A5LatentBridge(nn.Module):
    def __init__(
        self,
        drift: ConditionalA5Denoiser,
        *,
        n_timestep: int = 50,
        eps: float = 0.1,
        formula: str = "linear",
        loss_name: str = "mse",
        tail_weight_alpha: float = 0.0,
        tail_weight_max: float = 1.0,
    ) -> None:
        super().__init__()
        self.drift = drift
        self.n_timestep = int(n_timestep)
        self.eps = float(eps)
        if formula not in {"linear", "quadratic"}:
            raise ValueError(f"Unsupported bridge formula: {formula}")
        self.formula = str(formula)
        if loss_name not in {"mse", "tail_weighted_l1"}:
            raise ValueError(f"Unsupported bridge loss: {loss_name}")
        self.loss_name = str(loss_name)
        self.tail_weight_alpha = float(tail_weight_alpha)
        self.tail_weight_max = float(tail_weight_max)

    def _coefs(self, t: torch.Tensor, shape: torch.Size):
        view = (t.shape[0],) + (1,) * (len(shape) - 1)
        t_w = t.view(view)
        alpha = 1.0 - t_w
        beta = t_w if self.formula == "linear" else t_w.square()
        alpha_dot = -torch.ones_like(t_w)
        beta_dot = torch.ones_like(t_w) if self.formula == "linear" else 2.0 * t_w
        sigma = self.eps * (1.0 - t_w) * torch.sqrt(torch.clamp(t_w, min=0.0))
        sigma_dot = self.eps * (
            -torch.sqrt(torch.clamp(t_w, min=1.0e-6))
            + (1.0 - t_w) / (2.0 * torch.sqrt(torch.clamp(t_w, min=1.0e-6)))
        )
        return alpha, beta, alpha_dot, beta_dot, sigma, sigma_dot

    def forward(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        condition: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch = target.shape[0]
        t = torch.rand(batch, device=target.device, dtype=target.dtype)
        noise = torch.randn_like(target)
        alpha, beta, alpha_dot, beta_dot, sigma, sigma_dot = self._coefs(t, target.shape)
        z_t = alpha * source + beta * target + sigma * noise
        drift_true = alpha_dot * source + beta_dot * target + sigma_dot * noise
        drift_hat = self.drift(z_t, condition, t)
        raw_mse = torch.mean((drift_hat - drift_true) ** 2)
        raw_l1 = torch.mean(torch.abs(drift_hat - drift_true))
        if self.loss_name == "tail_weighted_l1":
            weight = 1.0 + self.tail_weight_alpha * torch.abs(target)
            weight = torch.clamp(weight, max=self.tail_weight_max)
            loss = torch.mean(weight * torch.abs(drift_hat - drift_true))
        else:
            loss = raw_mse
        return {
            "loss": loss,
            "bridge_loss": loss,
            "bridge_mse": raw_mse,
            "bridge_l1": raw_l1,
        }

    @torch.no_grad()
    def sample(
        self,
        source: torch.Tensor,
        condition: torch.Tensor,
        *,
        sampling_steps: int,
        stochastic: bool = True,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        steps = int(sampling_steps)
        z = source.clone()
        dt = 1.0 / max(steps, 1)
        for step in range(steps):
            t_value = torch.full(
                (z.shape[0],),
                step / max(steps, 1),
                device=z.device,
                dtype=z.dtype,
            )
            drift = self.drift(z, condition, t_value)
            z = z + dt * drift
            if stochastic and self.eps > 0.0 and step < steps - 1:
                sigma = self.eps * (1.0 - t_value).view(-1, 1, 1, 1)
                z = z + sigma * math.sqrt(dt) * torch.randn(
                    z.shape,
                    device=z.device,
                    dtype=z.dtype,
                    generator=generator,
                )
        return z


def build_a5_latent_generator(config: dict[str, Any]) -> nn.Module:
    model_cfg = config["model"]
    condition_channels = int(model_cfg["input_channels"])
    denoiser = ConditionalA5Denoiser(
        condition_channels=condition_channels,
        latent_channels=int(model_cfg.get("latent_channels", 1)),
        base_channels=int(model_cfg.get("base_channels", 64)),
        num_blocks=int(model_cfg.get("num_blocks", 4)),
        time_embed_dim=int(model_cfg.get("time_embed_dim", 128)),
        dropout=float(model_cfg.get("dropout", 0.05)),
    )
    variant = str(model_cfg.get("variant", "ddpm")).lower()
    if variant == "ddpm":
        diffusion_cfg = config.get("diffusion", {})
        return A5LatentDDPM(
            denoiser,
            num_train_timesteps=int(diffusion_cfg.get("num_train_timesteps", 200)),
            beta_schedule=str(diffusion_cfg.get("beta_schedule", "cosine")),
            linear_start=float(diffusion_cfg.get("linear_start", 1.0e-4)),
            linear_end=float(diffusion_cfg.get("linear_end", 2.0e-2)),
        )
    if variant == "bridge":
        bridge_cfg = config.get("bridge", {})
        loss_cfg = bridge_cfg.get("loss", {})
        return A5LatentBridge(
            denoiser,
            n_timestep=int(bridge_cfg.get("n_timestep", 50)),
            eps=float(bridge_cfg.get("eps", 0.1)),
            formula=str(bridge_cfg.get("formula", "linear")),
            loss_name=str(loss_cfg.get("name", "mse")),
            tail_weight_alpha=float(loss_cfg.get("tail_weight_alpha", 0.0)),
            tail_weight_max=float(loss_cfg.get("tail_weight_max", 1.0)),
        )
    raise ValueError(f"Unsupported A5 latent generative variant: {variant}")
