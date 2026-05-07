from __future__ import annotations

import torch

from geosciai2026.models import ConditionalCritic, ConditionalGenerator
from geosciai2026.training import count_parameters


def test_v1_generator_and_critic_shapes() -> None:
    generator = ConditionalGenerator(output_mode="rain")
    critic = ConditionalCritic()

    x_lr = torch.randn(2, 8, 10, 10)
    z_hr = torch.rand(2, 1, 50, 50)
    prediction = generator(x_lr, z_hr)
    score = critic(prediction, x_lr, z_hr)

    assert prediction.shape == (2, 1, 50, 50)
    assert torch.all(prediction >= 0)
    assert score.shape == (2, 1)


def test_v2_generator_and_critic_shapes() -> None:
    generator = ConditionalGenerator(output_mode="occurrence_amount")
    critic = ConditionalCritic(candidate_occurrence_channels=1)

    x_lr = torch.randn(2, 8, 10, 10)
    z_hr = torch.rand(2, 1, 50, 50)
    prediction = generator(x_lr, z_hr)
    score = critic(prediction["rain"], x_lr, z_hr, candidate_occ_prob=prediction["occ_prob"])

    assert prediction["occurrence_logits"].shape == (2, 1, 50, 50)
    assert prediction["amount_log"].shape == (2, 1, 50, 50)
    assert prediction["amount_raw"].shape == (2, 1, 50, 50)
    assert prediction["rain"].shape == (2, 1, 50, 50)
    assert torch.all(prediction["rain"] >= 0)
    assert score.shape == (2, 1)


def test_parameter_budget_is_reasonable() -> None:
    generator = ConditionalGenerator(output_mode="occurrence_amount")
    critic = ConditionalCritic(candidate_occurrence_channels=1)
    total_params = count_parameters(generator) + count_parameters(critic)
    assert 500_000 <= total_params <= 1_500_000
