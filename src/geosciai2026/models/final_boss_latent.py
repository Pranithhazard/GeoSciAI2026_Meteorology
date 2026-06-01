from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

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
        emb = torch.cat(
            [torch.sin(t[:, None] * freqs[None]), torch.cos(t[:, None] * freqs[None])], dim=1
        )
        if emb.shape[1] < self.dim:
            emb = torch.nn.functional.pad(emb, (0, self.dim - emb.shape[1]))
        return emb


class FiLMResBlock(nn.Module):
    def __init__(self, channels: int, time_dim: int, *, dropout: float = 0.0) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(float(dropout))
        self.time = nn.Linear(time_dim, channels * 2)

    def forward(self, x: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        scale, shift = self.time(time_emb).chunk(2, dim=1)
        scale = scale.view(x.shape[0], -1, 1, 1)
        shift = shift.view(x.shape[0], -1, 1, 1)
        h = self.conv1(torch.nn.functional.silu(self.norm1(x)))
        h = self.norm2(h) * (1.0 + scale) + shift
        h = self.conv2(self.dropout(torch.nn.functional.silu(h)))
        return x + h


class ConditionalLatentCore(nn.Module):
    def __init__(
        self,
        *,
        condition_channels: int,
        latent_channels: int,
        latent_inputs: int = 1,
        condition_features: int = 32,
        hidden_channels: int = 64,
        num_blocks: int = 4,
        time_embed_dim: int = 128,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.latent_inputs = int(latent_inputs)
        self.condition_encoder = nn.Sequential(
            nn.Conv2d(int(condition_channels), int(condition_features), kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(int(condition_features), int(condition_features), kernel_size=3, padding=1),
        )
        self.time = nn.Sequential(
            SinusoidalTimeEmbedding(int(time_embed_dim)),
            nn.Linear(int(time_embed_dim), int(hidden_channels)),
            nn.SiLU(),
            nn.Linear(int(hidden_channels), int(hidden_channels)),
        )
        self.input = nn.Conv2d(
            self.latent_channels * self.latent_inputs + int(condition_features),
            int(hidden_channels),
            kernel_size=3,
            padding=1,
        )
        self.blocks = nn.ModuleList(
            [
                FiLMResBlock(int(hidden_channels), int(hidden_channels), dropout=float(dropout))
                for _ in range(int(num_blocks))
            ]
        )
        groups = 8 if int(hidden_channels) % 8 == 0 else 1
        self.output = nn.Sequential(
            nn.GroupNorm(groups, int(hidden_channels)),
            nn.SiLU(),
            nn.Conv2d(int(hidden_channels), self.latent_channels, kernel_size=3, padding=1),
        )

    def forward(
        self,
        latents: torch.Tensor,
        condition: torch.Tensor,
        time: torch.Tensor,
    ) -> torch.Tensor:
        cond = self.condition_encoder(condition)
        h = self.input(torch.cat([latents, cond], dim=1))
        time_emb = self.time(time)
        for block in self.blocks:
            h = block(h, time_emb)
        return self.output(h)


class FinalBossDeterministicLatent(nn.Module):
    def __init__(
        self,
        *,
        condition_channels: int,
        latent_channels: int = 8,
        hidden_channels: int = 64,
        num_blocks: int = 4,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        groups = 8 if int(hidden_channels) % 8 == 0 else 1
        blocks: list[nn.Module] = [
            nn.Conv2d(int(condition_channels), int(hidden_channels), kernel_size=3, padding=1),
            nn.SiLU(),
        ]
        for _ in range(int(num_blocks)):
            blocks.append(_PlainResBlock(int(hidden_channels), dropout=float(dropout)))
        blocks.extend(
            [
                nn.GroupNorm(groups, int(hidden_channels)),
                nn.SiLU(),
                nn.Conv2d(int(hidden_channels), int(latent_channels), kernel_size=3, padding=1),
            ]
        )
        self.net = nn.Sequential(*blocks)

    def forward(self, condition: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"latent_norm": self.net(condition)}


class _PlainResBlock(nn.Module):
    def __init__(self, channels: int, *, dropout: float) -> None:
        super().__init__()
        groups = 8 if channels % 8 == 0 else 1
        self.block = nn.Sequential(
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.GroupNorm(groups, channels),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class FinalBossLatentDDPM(nn.Module):
    def __init__(
        self,
        core: ConditionalLatentCore,
        *,
        num_train_timesteps: int = 100,
        beta_schedule: str = "cosine",
        linear_start: float = 1.0e-4,
        linear_end: float = 2.0e-2,
    ) -> None:
        super().__init__()
        self.core = core
        self.schedule = GaussianDiffusionSchedule(
            num_train_timesteps=int(num_train_timesteps),
            beta_schedule=str(beta_schedule),
            linear_start=float(linear_start),
            linear_end=float(linear_end),
        )

    def forward(
        self,
        target: torch.Tensor,
        condition: torch.Tensor,
        *,
        event_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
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
        eps_hat = self.core(noisy, condition, timesteps.float())
        loss_map = (eps_hat - noise) ** 2
        if event_weight is not None:
            loss_map = loss_map * event_weight.view(-1, 1, 1, 1)
        loss = loss_map.mean()
        return {"loss": loss, "eps_loss": loss}

    @torch.no_grad()
    def sample(
        self,
        condition: torch.Tensor,
        *,
        sampling_steps: int = 50,
        sampler: str = "ddim",
        eta: float = 0.0,
        x0_clip: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        z = torch.randn(
            (
                condition.shape[0],
                self.core.latent_channels,
                condition.shape[-2],
                condition.shape[-1],
            ),
            device=condition.device,
            dtype=condition.dtype,
            generator=generator,
        )
        step_values = list(
            reversed(make_ddim_timesteps(self.schedule.num_train_timesteps, sampling_steps))
        )
        for index, timestep in enumerate(step_values):
            t = torch.full(
                (condition.shape[0],), int(timestep), device=condition.device, dtype=torch.long
            )
            eps_hat = self.core(z, condition, t.float())
            if sampler == "ddim":
                prev_timestep = step_values[index + 1] if index + 1 < len(step_values) else -1
                prev = torch.full(
                    (condition.shape[0],),
                    int(prev_timestep),
                    device=condition.device,
                    dtype=torch.long,
                )
                z = self.schedule.ddim_step(
                    x_t=z,
                    eps_hat=eps_hat,
                    timesteps=t,
                    prev_timesteps=prev,
                    eta=float(eta),
                    x0_clip=x0_clip,
                    generator=generator,
                )
            elif sampler == "ddpm":
                z = self.schedule.ddpm_step(
                    x_t=z,
                    eps_hat=eps_hat,
                    timesteps=t,
                    x0_clip=x0_clip,
                    generator=generator,
                )
            else:
                raise ValueError(f"Unsupported sampler: {sampler}")
        return z


class FinalBossLatentBridge(nn.Module):
    def __init__(
        self,
        core: ConditionalLatentCore,
        *,
        num_train_steps: int = 50,
        sigma_coef: float = 0.25,
        sigma_sample: float | None = None,
        beta_fn: str = "t",
        antithetic_sampling: bool = True,
    ) -> None:
        super().__init__()
        if beta_fn not in {"t", "t^2"}:
            raise ValueError(f"Unsupported beta_fn: {beta_fn}")
        self.core = core
        self.num_train_steps = int(num_train_steps)
        self.sigma_coef = float(sigma_coef)
        self.sigma_sample = float(sigma_coef if sigma_sample is None else sigma_sample)
        self.beta_fn = beta_fn
        self.antithetic_sampling = bool(antithetic_sampling)

    def _wide(self, t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        return t.view(t.shape[0], *([1] * (ref.ndim - 1)))

    def _coefs(self, t: torch.Tensor, ref: torch.Tensor, *, sample: bool = False):
        tw = self._wide(t, ref)
        alpha = 1.0 - tw
        beta = tw if self.beta_fn == "t" else tw.square()
        alpha_dot = -torch.ones_like(tw)
        beta_dot = torch.ones_like(tw) if self.beta_fn == "t" else 2.0 * tw
        sigma_value = self.sigma_sample if sample else self.sigma_coef
        sigma = sigma_value * (1.0 - tw)
        sigma_dot = -sigma_value * torch.ones_like(tw)
        return alpha, beta, alpha_dot, beta_dot, sigma, sigma_dot

    def _loss_one(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        condition: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor,
        *,
        sign: float,
    ) -> torch.Tensor:
        alpha, beta, alpha_dot, beta_dot, sigma, sigma_dot = self._coefs(t, target)
        w = self._wide(torch.sqrt(torch.clamp(t, min=0.0)), target) * noise
        interpolant = alpha * source + beta * target + sign * sigma * w
        drift_target = alpha_dot * source + beta_dot * target + sign * sigma_dot * w
        drift_hat = self.core(torch.cat([source, interpolant], dim=1), condition, t)
        return (drift_hat - drift_target) ** 2

    def forward(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        condition: torch.Tensor,
        *,
        event_weight: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        t = torch.randint(
            0,
            max(self.num_train_steps - 1, 1),
            (target.shape[0],),
            device=target.device,
        ).to(target.dtype) / max(self.num_train_steps - 1, 1)
        noise = torch.randn_like(target)
        loss_map = self._loss_one(source, target, condition, t, noise, sign=1.0)
        if self.antithetic_sampling:
            loss_map = 0.5 * (
                loss_map + self._loss_one(source, target, condition, t, noise, sign=-1.0)
            )
        if event_weight is not None:
            loss_map = loss_map * event_weight.view(-1, 1, 1, 1)
        loss = loss_map.mean()
        return {"loss": loss, "bridge_loss": loss}

    @torch.no_grad()
    def sample(
        self,
        source: torch.Tensor,
        condition: torch.Tensor,
        *,
        sampling_steps: int = 25,
        integrator: str = "em",
        sigma_sample: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        old_sigma = self.sigma_sample
        if sigma_sample is not None:
            self.sigma_sample = float(sigma_sample)
        try:
            steps = max(int(sampling_steps), 1)
            z = source.clone()
            dt = 1.0 / steps
            for step in range(steps):
                t = torch.full((z.shape[0],), step / steps, device=z.device, dtype=z.dtype)
                drift = self.core(torch.cat([source, z], dim=1), condition, t)
                z = z + dt * drift
                if integrator == "em" and step < steps - 1 and self.sigma_sample > 0.0:
                    _, _, _, _, sigma, _ = self._coefs(t, z, sample=True)
                    z = z + sigma * math.sqrt(dt) * torch.randn(
                        z.shape,
                        device=z.device,
                        dtype=z.dtype,
                        generator=generator,
                    )
                elif integrator != "euler" and integrator != "em":
                    raise ValueError(f"Unsupported SI integrator: {integrator}")
            return z
        finally:
            self.sigma_sample = old_sigma


def build_final_boss_latent_model(config: dict[str, Any]) -> nn.Module:
    model_cfg = config["model"]
    family = str(model_cfg.get("variant", "deterministic")).lower()
    condition_channels = int(model_cfg["input_channels"])
    latent_channels = int(model_cfg.get("latent_channels", 8))
    hidden_channels = int(model_cfg.get("hidden_channels", 64))
    num_blocks = int(model_cfg.get("num_blocks", 4))
    dropout = float(model_cfg.get("dropout", 0.05))
    if family == "deterministic":
        return FinalBossDeterministicLatent(
            condition_channels=condition_channels,
            latent_channels=latent_channels,
            hidden_channels=hidden_channels,
            num_blocks=num_blocks,
            dropout=dropout,
        )
    latent_inputs = 2 if family == "si" else 1
    core = ConditionalLatentCore(
        condition_channels=condition_channels,
        latent_channels=latent_channels,
        latent_inputs=latent_inputs,
        condition_features=int(model_cfg.get("condition_features", 32)),
        hidden_channels=hidden_channels,
        num_blocks=num_blocks,
        time_embed_dim=int(model_cfg.get("time_embed_dim", 128)),
        dropout=dropout,
    )
    if family == "ddpm":
        diffusion_cfg = config.get("diffusion", {})
        return FinalBossLatentDDPM(
            core,
            num_train_timesteps=int(diffusion_cfg.get("num_train_timesteps", 100)),
            beta_schedule=str(diffusion_cfg.get("beta_schedule", "cosine")),
            linear_start=float(diffusion_cfg.get("linear_start", 1.0e-4)),
            linear_end=float(diffusion_cfg.get("linear_end", 2.0e-2)),
        )
    if family == "si":
        si_cfg = config.get("interpolant", {})
        return FinalBossLatentBridge(
            core,
            num_train_steps=int(si_cfg.get("num_train_steps", 50)),
            sigma_coef=float(si_cfg.get("sigma_coef", 0.25)),
            sigma_sample=si_cfg.get("sigma_sample"),
            beta_fn=str(si_cfg.get("beta_fn", "t")),
            antithetic_sampling=bool(si_cfg.get("antithetic_sampling", True)),
        )
    raise ValueError(f"Unsupported final-boss latent variant: {family}")
