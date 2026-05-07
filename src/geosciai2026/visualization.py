from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_npz_array(path: str | Path, key: str | None = None) -> np.ndarray:
    path = Path(path)
    data = np.load(path)
    if key is None:
        key = data.files[0]
    return np.asarray(data[key])


def ensure_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[0] == 1:
        return arr[0]
    raise ValueError(f"Expected a 2D array or a singleton-leading 3D array, got {arr.shape}")


def upsample_10to50_bilinear(x10: np.ndarray) -> np.ndarray:
    if x10.shape != (10, 10):
        raise ValueError(f"Expected a (10, 10) array, got {x10.shape}")
    x = np.arange(10, dtype=np.float64)
    x_out = np.linspace(0.0, 9.0, 50, dtype=np.float64)
    temp = np.empty((10, 50), dtype=np.float64)
    for row in range(10):
        temp[row] = np.interp(x_out, x, x10[row].astype(np.float64, copy=False))
    out = np.empty((50, 50), dtype=np.float64)
    for col in range(50):
        out[:, col] = np.interp(x_out, x, temp[:, col])
    return out.astype(np.float32)


def save_heatmap(
    arr: np.ndarray,
    out_path: str | Path,
    *,
    title: str,
    cmap: str = "viridis",
    colorbar_label: str = "Value",
    grid_every: int | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    arr2d = ensure_2d(arr)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(arr2d, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    if grid_every is not None:
        height, width = arr2d.shape
        ax.set_xticks(range(0, width, grid_every))
        ax.set_yticks(range(0, height, grid_every))
        ax.set_xticks(np.arange(-0.5, width, 1.0), minor=True)
        ax.set_yticks(np.arange(-0.5, height, 1.0), minor=True)
        ax.grid(which="minor", color="gray", linewidth=0.2)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(colorbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_three_panel_comparison(
    left: np.ndarray,
    middle: np.ndarray,
    right: np.ndarray,
    out_path: str | Path,
    *,
    left_title: str,
    middle_title: str,
    right_title: str,
    super_title: str,
    cmap: str = "viridis",
    colorbar_label: str = "Value",
) -> None:
    left2d = ensure_2d(left)
    middle2d = ensure_2d(middle)
    right2d = ensure_2d(right)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vmin = float(np.nanmin([left2d.min(), middle2d.min(), right2d.min()]))
    vmax = float(np.nanmax([left2d.max(), middle2d.max(), right2d.max()]))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), constrained_layout=True)
    arrays = [left2d, middle2d, right2d]
    titles = [left_title, middle_title, right_title]
    for ax, arr, title in zip(axes, arrays, titles, strict=True):
        im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
    fig.suptitle(super_title)
    cbar = fig.colorbar(im, ax=axes, shrink=0.9)
    cbar.set_label(colorbar_label)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
