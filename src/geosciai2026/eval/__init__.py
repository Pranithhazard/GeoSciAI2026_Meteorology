"""Evaluation helpers for GeoSciAI2026."""

from .hr_rain_autoencoder import (
    evaluate_hr_rain_autoencoder,
    summarize_observable_metrics,
    summarize_reconstruction_metrics,
)
from .lr_meteorology_autoencoder import (
    evaluate_lr_meteorology_autoencoder,
    summarize_lr_meteorology_metrics,
)
from .metrics import compute_raw_rmse, rmse_from_sum_and_count
from .pixel_diffusion import evaluate_pixel_base, evaluate_pixel_resdiff, summarize_pixel_metrics

__all__ = [
    "compute_raw_rmse",
    "evaluate_hr_rain_autoencoder",
    "evaluate_lr_meteorology_autoencoder",
    "evaluate_pixel_base",
    "evaluate_pixel_resdiff",
    "rmse_from_sum_and_count",
    "summarize_observable_metrics",
    "summarize_lr_meteorology_metrics",
    "summarize_reconstruction_metrics",
    "summarize_pixel_metrics",
]
