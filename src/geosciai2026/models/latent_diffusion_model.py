from __future__ import annotations

import torch
from torch import nn

from geosciai2026.training.latent_diffusion_utils import (
    GaussianDiffusionSchedule,
    make_ddim_timesteps,
)

from .latent_diffusion_conditioner import LatentDiffusionConditioner
from .latent_diffusion_unet import LatentDiffusionUNet


class ConditionalLatentDiffusionModel(nn.Module):
    def __init__(
        self,
        *,
        lr_channels: int,
        prior_use_hr_topography: bool,
        hr_topography_channels: int = 1,
        temporal_window: int = 8,
        temporal_compression: str = "average",
        base_channels: int = 32,
        recurrent_channels: tuple[int, int, int] = (32, 64, 64),
        latent_feature_channels: int = 32,
        cond_channels: int = 32,
        latent_channels: int = 8,
        latent_hw: tuple[int, int] = (7, 7),
        dropout: float = 0.15,
        recurrent_dropout: float = 0.0,
        denoiser_base_channels: int = 64,
        time_embed_dim: int = 128,
        diffusion_num_train_timesteps: int = 200,
        diffusion_beta_schedule: str = "linear",
        diffusion_linear_start: float = 1.0e-4,
        diffusion_linear_end: float = 2.0e-2,
        p_uncond: float = 0.1,
        guidance_scale: float = 1.0,
        ddim_eta: float = 0.0,
        latent_scaling_enabled: bool = True,
        latent_scale_factor: float = 1.0,
    ) -> None:
        super().__init__()
        self.latent_channels = int(latent_channels)
        self.latent_hw = tuple(int(v) for v in latent_hw)
        self.prior_use_hr_topography = bool(prior_use_hr_topography)
        self.p_uncond = float(p_uncond)
        self.guidance_scale = float(guidance_scale)
        self.ddim_eta = float(ddim_eta)
        self.latent_scaling_enabled = bool(latent_scaling_enabled)
        self.latent_scale_factor = float(latent_scale_factor)

        self.conditioner = LatentDiffusionConditioner(
            lr_channels=lr_channels,
            prior_use_hr_topography=self.prior_use_hr_topography,
            hr_topography_channels=hr_topography_channels,
            temporal_window=temporal_window,
            temporal_compression=temporal_compression,
            base_channels=base_channels,
            recurrent_channels=recurrent_channels,
            latent_feature_channels=latent_feature_channels,
            cond_channels=cond_channels,
            latent_hw=self.latent_hw,
            dropout=dropout,
            recurrent_dropout=recurrent_dropout,
        )
        self.denoiser = LatentDiffusionUNet(
            latent_channels=self.latent_channels,
            cond_channels=cond_channels,
            base_channels=denoiser_base_channels,
            time_embed_dim=time_embed_dim,
            dropout=dropout,
        )
        self.schedule = GaussianDiffusionSchedule(
            num_train_timesteps=diffusion_num_train_timesteps,
            beta_schedule=diffusion_beta_schedule,
            linear_start=diffusion_linear_start,
            linear_end=diffusion_linear_end,
        )

    def set_latent_scale_factor(self, scale_factor: float) -> None:
        self.latent_scale_factor = float(scale_factor)

    def scale_latent(self, latent: torch.Tensor) -> torch.Tensor:
        if not self.latent_scaling_enabled:
            return latent
        scale = max(self.latent_scale_factor, 1.0e-6)
        return latent / scale

    def unscale_latent(self, latent: torch.Tensor) -> torch.Tensor:
        if not self.latent_scaling_enabled:
            return latent
        return latent * max(self.latent_scale_factor, 1.0e-6)

    def condition(
        self,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.conditioner(
            x_lr,
            z_hr if self.prior_use_hr_topography else None,
        )

    def denoise(
        self,
        z_t: torch.Tensor,
        timesteps: torch.Tensor,
        cond: torch.Tensor,
    ) -> torch.Tensor:
        return self.denoiser(z_t, timesteps, cond)

    def predict_x0_scaled(
        self,
        z_t: torch.Tensor,
        timesteps: torch.Tensor,
        eps_hat: torch.Tensor,
    ) -> torch.Tensor:
        return self.schedule.predict_start_from_noise(z_t, timesteps, eps_hat)

    def predict_x0(
        self,
        z_t: torch.Tensor,
        timesteps: torch.Tensor,
        eps_hat: torch.Tensor,
    ) -> torch.Tensor:
        return self.unscale_latent(self.predict_x0_scaled(z_t, timesteps, eps_hat))

    def forward(
        self,
        z_t: torch.Tensor,
        timesteps: torch.Tensor,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor | None = None,
        *,
        drop_condition: bool = False,
    ) -> dict[str, torch.Tensor]:
        cond = self.condition(x_lr, z_hr=z_hr)
        if drop_condition:
            cond = torch.zeros_like(cond)
        eps_hat = self.denoise(z_t, timesteps, cond)
        return {"eps_hat": eps_hat, "cond": cond}

    def sample_condition_dropout(self, cond: torch.Tensor) -> torch.Tensor:
        if self.p_uncond <= 0.0:
            return cond
        mask = (
            torch.rand(cond.size(0), 1, 1, 1, device=cond.device, dtype=cond.dtype) >= self.p_uncond
        )
        return cond * mask

    @torch.no_grad()
    def sample_latent(
        self,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor | None = None,
        *,
        guidance_scale: float | None = None,
        sampling_steps: int = 25,
        seed: int | None = None,
    ) -> dict[str, torch.Tensor]:
        guidance = self.guidance_scale if guidance_scale is None else float(guidance_scale)
        cond = self.condition(x_lr, z_hr=z_hr)
        uncond = torch.zeros_like(cond)
        batch_size = x_lr.size(0)
        generator = None
        if seed is not None:
            generator = torch.Generator(device=x_lr.device)
            generator.manual_seed(seed)
        latent_scaled = torch.randn(
            batch_size,
            self.latent_channels,
            *self.latent_hw,
            device=x_lr.device,
            dtype=cond.dtype,
            generator=generator,
        )
        timesteps = list(
            reversed(make_ddim_timesteps(self.schedule.num_train_timesteps, sampling_steps))
        )

        for index, timestep in enumerate(timesteps):
            prev_timestep = timesteps[index + 1] if index + 1 < len(timesteps) else -1
            t = torch.full((batch_size,), int(timestep), device=x_lr.device, dtype=torch.long)
            prev_t = torch.full(
                (batch_size,),
                int(prev_timestep),
                device=x_lr.device,
                dtype=torch.long,
            )

            eps_cond = self.denoise(latent_scaled, t, cond)
            if guidance == 1.0:
                eps_hat = eps_cond
            else:
                eps_uncond = self.denoise(latent_scaled, t, uncond)
                eps_hat = eps_uncond + guidance * (eps_cond - eps_uncond)

            latent_scaled = self.schedule.ddim_step(
                x_t=latent_scaled,
                eps_hat=eps_hat,
                timesteps=t,
                prev_timesteps=prev_t,
                eta=self.ddim_eta,
                generator=generator,
            )

        return {
            "z_sample_scaled": latent_scaled,
            "z_sample": self.unscale_latent(latent_scaled),
            "cond": cond,
        }
