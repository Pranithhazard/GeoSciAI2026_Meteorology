from __future__ import annotations

import math

import torch


def compute_raw_rmse(prediction: torch.Tensor, target: torch.Tensor) -> float:
    mse = torch.mean((prediction - target) ** 2)
    return float(torch.sqrt(mse).item())


def rmse_from_sum_and_count(sum_squared_error: float, count: int) -> float:
    if count <= 0:
        raise ValueError("count must be positive")
    return math.sqrt(sum_squared_error / count)
