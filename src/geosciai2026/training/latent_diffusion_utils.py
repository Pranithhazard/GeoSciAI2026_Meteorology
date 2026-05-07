from __future__ import annotations

import numpy as np
import torch
from torch import nn


def make_beta_schedule(
    schedule: str,
    n_timestep: int,
    *,
    linear_start: float = 1.0e-4,
    linear_end: float = 2.0e-2,
) -> np.ndarray:
    if schedule == "cosine":
        steps = n_timestep + 1
        x = np.linspace(0, n_timestep, steps, dtype=np.float64)
        alphas_cumprod = np.cos(((x / n_timestep) + 0.008) / 1.008 * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return np.clip(betas, 1.0e-8, 0.999)
    if schedule != "linear":
        raise ValueError(f"Unsupported beta schedule: {schedule}")
    return np.linspace(linear_start, linear_end, n_timestep, dtype=np.float64)


def extract(buffer: torch.Tensor, timesteps: torch.Tensor, x_shape: torch.Size) -> torch.Tensor:
    values = buffer.gather(0, timesteps)
    return values.reshape((timesteps.shape[0],) + (1,) * (len(x_shape) - 1))


def make_ddim_timesteps(num_train_timesteps: int, sampling_steps: int) -> list[int]:
    if sampling_steps <= 0:
        raise ValueError("sampling_steps must be positive")
    if sampling_steps >= num_train_timesteps:
        return list(range(num_train_timesteps))
    timesteps = np.linspace(0, num_train_timesteps - 1, sampling_steps, dtype=np.int64)
    timesteps = np.unique(timesteps)
    return [int(t) for t in timesteps.tolist()]


class GaussianDiffusionSchedule(nn.Module):
    def __init__(
        self,
        *,
        num_train_timesteps: int,
        beta_schedule: str = "linear",
        linear_start: float = 1.0e-4,
        linear_end: float = 2.0e-2,
    ) -> None:
        super().__init__()
        betas = make_beta_schedule(
            beta_schedule,
            num_train_timesteps,
            linear_start=linear_start,
            linear_end=linear_end,
        )
        alphas = 1.0 - betas
        alphas_cumprod = np.cumprod(alphas, axis=0)
        alphas_cumprod_prev = np.append(1.0, alphas_cumprod[:-1])

        def to_torch(x):
            return torch.tensor(x, dtype=torch.float32)

        self.num_train_timesteps = int(num_train_timesteps)
        self.register_buffer("betas", to_torch(betas))
        self.register_buffer("alphas", to_torch(alphas))
        self.register_buffer("alphas_cumprod", to_torch(alphas_cumprod))
        self.register_buffer("alphas_cumprod_prev", to_torch(alphas_cumprod_prev))
        self.register_buffer("sqrt_alphas_cumprod", to_torch(np.sqrt(alphas_cumprod)))
        self.register_buffer(
            "sqrt_one_minus_alphas_cumprod",
            to_torch(np.sqrt(1.0 - alphas_cumprod)),
        )
        self.register_buffer("sqrt_recip_alphas_cumprod", to_torch(np.sqrt(1.0 / alphas_cumprod)))
        self.register_buffer(
            "sqrt_recipm1_alphas_cumprod",
            to_torch(np.sqrt(1.0 / alphas_cumprod - 1.0)),
        )
        posterior_variance = (
            betas * (1.0 - alphas_cumprod_prev) / np.maximum(1.0 - alphas_cumprod, 1.0e-20)
        )
        self.register_buffer("posterior_variance", to_torch(posterior_variance))
        self.register_buffer(
            "posterior_log_variance_clipped",
            to_torch(np.log(np.maximum(posterior_variance, 1.0e-20))),
        )
        self.register_buffer(
            "posterior_mean_coef1",
            to_torch(betas * np.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod)),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            to_torch((1.0 - alphas_cumprod_prev) * np.sqrt(alphas) / (1.0 - alphas_cumprod)),
        )

    def q_sample(
        self,
        x_start: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        return (
            extract(self.sqrt_alphas_cumprod, timesteps, x_start.shape) * x_start
            + extract(self.sqrt_one_minus_alphas_cumprod, timesteps, x_start.shape) * noise
        )

    def predict_start_from_noise(
        self,
        x_t: torch.Tensor,
        timesteps: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor:
        return (
            extract(self.sqrt_recip_alphas_cumprod, timesteps, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_cumprod, timesteps, x_t.shape) * noise
        )

    def ddim_step(
        self,
        *,
        x_t: torch.Tensor,
        eps_hat: torch.Tensor,
        timesteps: torch.Tensor,
        prev_timesteps: torch.Tensor,
        eta: float,
        x0_clip: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        x0_hat = self.predict_start_from_noise(x_t, timesteps, eps_hat)
        if x0_clip is not None:
            x0_hat = torch.clamp(x0_hat, min=-float(x0_clip), max=float(x0_clip))

        alpha_t = extract(self.alphas_cumprod, timesteps, x_t.shape)
        alpha_prev = torch.where(
            prev_timesteps[:, None, None, None] >= 0,
            extract(
                self.alphas_cumprod,
                torch.clamp(prev_timesteps, min=0),
                x_t.shape,
            ),
            torch.ones_like(alpha_t),
        )

        sigma = (
            eta
            * torch.sqrt((1.0 - alpha_prev) / (1.0 - alpha_t))
            * torch.sqrt(torch.clamp(1.0 - alpha_t / alpha_prev, min=0.0))
        )
        if float(eta) > 0.0:
            noise = torch.randn(
                x_t.shape,
                device=x_t.device,
                dtype=x_t.dtype,
                generator=generator,
            )
        else:
            noise = torch.zeros_like(x_t)
        dir_coeff = torch.sqrt(torch.clamp(1.0 - alpha_prev - sigma**2, min=0.0))
        x_prev = torch.sqrt(alpha_prev) * x0_hat + dir_coeff * eps_hat + sigma * noise

        final_mask = (prev_timesteps < 0).view(-1, 1, 1, 1)
        return torch.where(final_mask, x0_hat, x_prev)

    def ddpm_step(
        self,
        *,
        x_t: torch.Tensor,
        eps_hat: torch.Tensor,
        timesteps: torch.Tensor,
        x0_clip: float | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        x0_hat = self.predict_start_from_noise(x_t, timesteps, eps_hat)
        if x0_clip is not None:
            x0_hat = torch.clamp(x0_hat, min=-float(x0_clip), max=float(x0_clip))
        mean = (
            extract(self.posterior_mean_coef1, timesteps, x_t.shape) * x0_hat
            + extract(self.posterior_mean_coef2, timesteps, x_t.shape) * x_t
        )
        log_variance = extract(self.posterior_log_variance_clipped, timesteps, x_t.shape)
        noise = torch.randn(
            x_t.shape,
            device=x_t.device,
            dtype=x_t.dtype,
            generator=generator,
        )
        nonzero_mask = (timesteps != 0).float().reshape(
            timesteps.shape[0], *([1] * (x_t.ndim - 1))
        )
        return mean + nonzero_mask * torch.exp(0.5 * log_variance) * noise
