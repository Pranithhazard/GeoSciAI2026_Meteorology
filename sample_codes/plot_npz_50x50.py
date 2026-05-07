#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt


def load_npz_array(path, key):
    data = np.load(path)

    if key is None:
        key = list(data.keys())[0]
        print(f"[INFO] key未指定 → '{key}' を使用")

    arr = data[key]

    # ★ ここが重要 ★
#    if arr.ndim == 3 and arr.shape[0] == 1:
    if arr.ndim == 3:
        arr = arr[0]   # (1, 50, 50) → (50, 50)

    if arr.shape != (50, 50):
        raise ValueError(f"配列サイズが 50x50 ではありません: {arr.shape}")

    return arr, key


def plot_50x50(arr, title, out=None,
               cmap="viridis",
               vmin=None, vmax=None):

    fig, ax = plt.subplots(figsize=(7, 6))

    im = ax.imshow(
        arr,
        origin="lower",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax
    )

    ax.set_title(title)
    ax.set_xlabel("X")
    ax.set_ylabel("Y")

    ax.set_xticks(range(0, 50, 5))
    ax.set_yticks(range(0, 50, 5))

    ax.set_xticks(np.arange(-.5, 50, 1), minor=True)
    ax.set_yticks(np.arange(-.5, 50, 1), minor=True)
    ax.grid(which="minor", color="gray", linewidth=0.2)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Value")

    fig.tight_layout()

    if out:
        fig.savefig(out, dpi=200)
        print(f"[SAVE] {out}")

    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("npz")
    parser.add_argument("--key")
    parser.add_argument("--out")
    parser.add_argument("--cmap", default="viridis")
    parser.add_argument("--vmin", type=float)
    parser.add_argument("--vmax", type=float)
    args = parser.parse_args()

    arr, key = load_npz_array(Path(args.npz), args.key)

    plot_50x50(
        arr,
        title=f"{Path(args.npz).name} : {key}",
        out=args.out,
        cmap=args.cmap,
        vmin=args.vmin,
        vmax=args.vmax
    )


if __name__ == "__main__":
    main()

