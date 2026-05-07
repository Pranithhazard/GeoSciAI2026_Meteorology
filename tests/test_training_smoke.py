from __future__ import annotations

import torch
from torch import optim

from geosciai2026.models import ConditionalCritic, ConditionalGenerator
from geosciai2026.training.engine import (
    make_grad_scaler,
    run_content_pretrain_epoch,
    run_gan_epoch,
)


def test_v2_content_and_gan_step_are_finite() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    generator = ConditionalGenerator(
        base_channels=32,
        lr_blocks=2,
        hr_blocks=2,
        output_mode="occurrence_amount",
    ).to(device)
    critic = ConditionalCritic(
        candidate_occurrence_channels=1,
        widths=(16, 32, 64, 64),
    ).to(device)
    optimizer_g = optim.Adam(generator.parameters(), lr=1e-4, betas=(0.5, 0.9))
    optimizer_c = optim.Adam(critic.parameters(), lr=1e-4, betas=(0.5, 0.9))

    rain = torch.rand(4, 1, 50, 50, device=device)
    wet_target = (rain >= 0.1).float()
    batch = {
        "x_lr": torch.randn(4, 8, 10, 10, device=device),
        "z_hr": torch.rand(4, 1, 50, 50, device=device),
        "y_hr": rain,
        "wet_target": wet_target,
        "amount_target_log": torch.log1p(rain),
        "year": torch.full((4,), 1998, device=device),
        "timestep": torch.arange(4, device=device),
    }
    loader = [batch]
    loss_weights = {
        "occurrence": 4.0,
        "amount": 2.0,
        "raw": 10.0,
        "log": 1.0,
        "adversarial": 0.05,
    }

    warm_metrics = run_content_pretrain_epoch(
        generator,
        loader,
        optimizer_g,
        device=device,
        amp_enabled=False,
        loss_weights=loss_weights,
        occurrence_pos_weight=4.0,
        amount_loss_type="l1",
        scaler=make_grad_scaler(device, False),
    )
    gan_metrics = run_gan_epoch(
        generator,
        critic,
        loader,
        optimizer_g,
        optimizer_c,
        device=device,
        amp_enabled=False,
        gradient_penalty_weight=10.0,
        critic_steps=1,
        train_ensemble_size=2,
        loss_weights=loss_weights,
        occurrence_pos_weight=4.0,
        amount_loss_type="l1",
        scaler_g=make_grad_scaler(device, False),
        scaler_c=make_grad_scaler(device, False),
    )

    assert torch.isfinite(torch.tensor(warm_metrics["generator_loss"]))
    assert torch.isfinite(torch.tensor(warm_metrics["occurrence_loss"]))
    assert torch.isfinite(torch.tensor(warm_metrics["amount_loss"]))
    assert torch.isfinite(torch.tensor(gan_metrics["generator_loss"]))
    assert torch.isfinite(torch.tensor(gan_metrics["critic_loss"]))
    assert torch.isfinite(torch.tensor(gan_metrics["gradient_penalty"]))
