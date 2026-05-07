from __future__ import annotations

import math

import torch

from geosciai2026.eval import compute_raw_rmse, rmse_from_sum_and_count


def test_rmse_zero_for_equal_tensors() -> None:
    tensor = torch.ones(3, 1, 5, 5)
    assert compute_raw_rmse(tensor, tensor) == 0.0


def test_rmse_from_sum_and_count_matches_expected() -> None:
    assert math.isclose(rmse_from_sum_and_count(25.0, 25), 1.0)
