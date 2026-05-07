from __future__ import annotations

import torch

from geosciai2026.training.losses import masked_amount_loss, occurrence_bce_loss, raw_content_loss


def test_occurrence_bce_loss_is_finite() -> None:
    logits = torch.zeros(2, 1, 4, 4)
    target = torch.zeros(2, 1, 4, 4)
    target[:, :, 1:3, 1:3] = 1.0
    loss = occurrence_bce_loss(logits, target, positive_weight=4.0)
    assert torch.isfinite(loss)


def test_masked_amount_loss_handles_all_dry_batch() -> None:
    prediction = torch.zeros(2, 1, 4, 4, requires_grad=True)
    target = torch.zeros(2, 1, 4, 4)
    wet_target = torch.zeros(2, 1, 4, 4)
    loss = masked_amount_loss(prediction, target, wet_target, loss_type="l1")
    assert torch.isfinite(loss)
    loss.backward()
    assert prediction.grad is not None


def test_raw_content_loss_matches_simple_case() -> None:
    prediction = torch.ones(1, 1, 2, 2)
    target = torch.zeros(1, 1, 2, 2)
    loss = raw_content_loss(prediction, target)
    assert torch.isclose(loss, torch.tensor(1.0))
