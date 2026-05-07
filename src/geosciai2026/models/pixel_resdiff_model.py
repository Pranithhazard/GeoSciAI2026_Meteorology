from __future__ import annotations

import torch
from torch import nn

from geosciai2026.training.latent_diffusion_utils import (
    GaussianDiffusionSchedule,
    make_ddim_timesteps,
)

from .latent_diffusion_unet import timestep_embedding
from .pixel_base_unet import PixelResidualDenoiser


class PixelResidualDiffusionModel(nn.Module):
    def __init__(
        self,
        *,
        lr_channels: int,
        temporal_window: int = 8,
        base_channels: int = 48,
        time_embed_dim: int = 128,
        dropout: float = 0.05,
        diffusion_num_train_timesteps: int = 1000,
        diffusion_beta_schedule: str = "cosine",
        diffusion_linear_start: float = 1.0e-4,
        diffusion_linear_end: float = 2.0e-2,
        ddim_eta: float = 0.0,
        sample_residual_clip: float | None = 20.0,
    ) -> None:
        super().__init__()
        self.ddim_eta = float(ddim_eta)
        self.sample_residual_clip = (
            None if sample_residual_clip is None else float(sample_residual_clip)
        )
        self.denoiser = PixelResidualDenoiser(
            lr_channels=lr_channels,
            temporal_window=temporal_window,
            base_channels=base_channels,
            time_embed_dim=time_embed_dim,
            dropout=dropout,
        )
        self.schedule = GaussianDiffusionSchedule(
            num_train_timesteps=diffusion_num_train_timesteps,
            beta_schedule=diffusion_beta_schedule,
            linear_start=diffusion_linear_start,
            linear_end=diffusion_linear_end,
        )

    def denoise(
        self,
        residual_t: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor,
        base_s: torch.Tensor,
    ) -> torch.Tensor:
        return self.denoiser(
            residual_t,
            timesteps,
            x_lr=x_lr,
            z_hr=z_hr,
            base_s=base_s,
            time_embedding_fn=timestep_embedding,
        )

    def forward(
        self,
        residual_t: torch.Tensor,
        timesteps: torch.Tensor,
        *,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor,
        base_s: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        return {
            "eps_hat": self.denoise(
                residual_t,
                timesteps,
                x_lr=x_lr,
                z_hr=z_hr,
                base_s=base_s,
            )
        }

    @torch.no_grad()
    def sample_residual(
        self,
        *,
        x_lr: torch.Tensor,
        z_hr: torch.Tensor,
        base_s: torch.Tensor,
        sampler: str = "ddim",
        sampling_steps: int = 50,
        seed: int | None = None,
    ) -> dict[str, torch.Tensor]:
        generator = None
        if seed is not None:
            generator = torch.Generator(device=x_lr.device)
            generator.manual_seed(int(seed))

        residual = torch.randn(
            base_s.shape,
            device=base_s.device,
            dtype=base_s.dtype,
            generator=generator,
        )
        sampler = sampler.lower()
        if sampler not in {"ddim", "ddpm"}:
            raise ValueError(f"Unsupported sampler: {sampler}")

        if sampler == "ddpm":
            timesteps = list(reversed(range(self.schedule.num_train_timesteps)))
            if sampling_steps < self.schedule.num_train_timesteps:
                timesteps = list(
                    reversed(
                        make_ddim_timesteps(
                            self.schedule.num_train_timesteps,
                            sampling_steps,
                        )
                    )
                )
            for timestep in timesteps:
                t = torch.full((x_lr.size(0),), int(timestep), device=x_lr.device, dtype=torch.long)
                eps_hat = self.denoise(residual, t, x_lr=x_lr, z_hr=z_hr, base_s=base_s)
                residual = self.schedule.ddpm_step(
                    x_t=residual,
                    eps_hat=eps_hat,
                    timesteps=t,
                    x0_clip=self.sample_residual_clip,
                    generator=generator,
                )
            return {"residual_std": residual}

        timesteps = list(
            reversed(make_ddim_timesteps(self.schedule.num_train_timesteps, sampling_steps))
        )
        for index, timestep in enumerate(timesteps):
            prev_timestep = timesteps[index + 1] if index + 1 < len(timesteps) else -1
            t = torch.full((x_lr.size(0),), int(timestep), device=x_lr.device, dtype=torch.long)
            prev_t = torch.full(
                (x_lr.size(0),),
                int(prev_timestep),
                device=x_lr.device,
                dtype=torch.long,
            )
            eps_hat = self.denoise(residual, t, x_lr=x_lr, z_hr=z_hr, base_s=base_s)
            residual = self.schedule.ddim_step(
                x_t=residual,
                eps_hat=eps_hat,
                timesteps=t,
                prev_timesteps=prev_t,
                eta=self.ddim_eta,
                x0_clip=self.sample_residual_clip,
                generator=generator,
            )
        if self.sample_residual_clip is not None:
            residual = torch.clamp(
                residual,
                min=-self.sample_residual_clip,
                max=self.sample_residual_clip,
            )
        return {"residual_std": residual}
