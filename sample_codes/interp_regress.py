#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import numpy as np


def build_linear_interp_matrix(n_in: int, n_out: int) -> np.ndarray:
    x_out = np.linspace(0.0, float(n_in - 1), n_out, dtype=np.float64)
    M = np.zeros((n_out, n_in), dtype=np.float64)

    for j, xo in enumerate(x_out):
        i0 = int(np.floor(xo))
        i1 = min(i0 + 1, n_in - 1)
        w1 = xo - i0
        w0 = 1.0 - w1
        M[j, i0] += w0
        M[j, i1] += w1

    return M


def upsample_10to50_bilinear(x10: np.ndarray, My: np.ndarray, Mx: np.ndarray) -> np.ndarray:
    if x10.ndim != 3 or x10.shape[1:] != (10, 10):
        raise ValueError(f"x10 must be (T,10,10). got {x10.shape}")

    T = x10.shape[0]
    x50 = np.empty((T, 50, 50), dtype=np.float32)

    for t in range(T):
        x = x10[t].astype(np.float64, copy=False)
        x50[t] = (My @ x @ Mx).astype(np.float32)

    return x50


def per_grid_linear_regression(x: np.ndarray, y: np.ndarray):
    """
    x, y: (T,50,50)
    各格子ごとに y = a*x + b を学習
    """
    if x.shape != y.shape or x.ndim != 3 or x.shape[1:] != (50, 50):
        raise ValueError(f"x,y must be (T,50,50). got x={x.shape}, y={y.shape}")

    T = x.shape[0]
    P = 50 * 50

    X = x.reshape(T, P).astype(np.float64, copy=False)
    Y = y.reshape(T, P).astype(np.float64, copy=False)

    valid = np.isfinite(X) & np.isfinite(Y)

    Xv = np.where(valid, X, 0.0)
    Yv = np.where(valid, Y, 0.0)
    w = valid.astype(np.float64)

    n = w.sum(axis=0)
    sumx = Xv.sum(axis=0)
    sumy = Yv.sum(axis=0)
    sumxx = (Xv * Xv).sum(axis=0)
    sumxy = (Xv * Yv).sum(axis=0)

    eps = 1e-12
    n_safe = np.where(n > 0, n, np.nan)

    var_x = sumxx - (sumx * sumx) / n_safe
    cov_xy = sumxy - (sumx * sumy) / n_safe

    a = cov_xy / (var_x + eps)
    meanx = sumx / n_safe
    meany = sumy / n_safe
    b = meany - a * meanx

    # 学習データ上のR2
    yhat = a[None, :] * X + b[None, :]
    resid = np.where(valid, Y - yhat, 0.0)
    sse = (resid * resid).sum(axis=0)

    dy = np.where(valid, Y - meany[None, :], 0.0)
    sst = (dy * dy).sum(axis=0)

    r2 = 1.0 - sse / (sst + eps)

    bad = (n < 2) | (~np.isfinite(a)) | (~np.isfinite(b)) | (var_x < eps)
    a[bad] = np.nan
    b[bad] = np.nan
    r2[bad] = np.nan

    return (
        a.reshape(50, 50).astype(np.float32),
        b.reshape(50, 50).astype(np.float32),
        n.reshape(50, 50).astype(np.int32),
        r2.reshape(50, 50).astype(np.float32),
    )


def apply_regression(x: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    x: (T,50,50), a,b: (50,50)
    """
    return (a[None, :, :] * x + b[None, :, :]).astype(np.float32)


def load_npz_array(npz_path, key) -> np.ndarray:
    data = np.load(npz_path)
    if key is None:
        key = list(data.keys())[0]
        print(f"[INFO] {npz_path.name}: key未指定 → '{key}' を使用")
    if key not in data:
        raise KeyError(f"{npz_path} に key='{key}' がありません。keys={list(data.keys())}")
    return data[key]


def normalize_array_shape(arr, expected_hw, name) -> np.ndarray:
    """
    想定:
      (T,H,W)
      (1,T,H,W) -> (T,H,W)
    """
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim != 3 or arr.shape[1:] != expected_hw:
        raise ValueError(f"{name} must be (T,{expected_hw[0]},{expected_hw[1]}). got {arr.shape}")

    return arr


def plot_side_by_side_first_timestep(fine: np.ndarray, pred: np.ndarray, out_png: Path,
                                     title_left: str = "Original (50x50)",
                                     title_right: str = "Regression estimate (pred)",
                                     cmap: str = "viridis"):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as e:
        raise ModuleNotFoundError(
            "図化には matplotlib が必要です。例: python -m pip install matplotlib"
        ) from e

    if fine.ndim != 3 or pred.ndim != 3:
        raise ValueError(f"fine/pred must be (T,50,50). got fine={fine.shape}, pred={pred.shape}")
    if fine.shape != pred.shape:
        raise ValueError(f"fine and pred shapes differ: fine={fine.shape}, pred={pred.shape}")

    f0 = fine[0]
    p0 = pred[0]

    vmin = np.nanmin([np.nanmin(f0), np.nanmin(p0)])
    vmax = np.nanmax([np.nanmax(f0), np.nanmax(p0)])

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)

    im0 = axes[0].imshow(f0, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    axes[0].set_title(title_left)
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")

    im1 = axes[1].imshow(p0, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    axes[1].set_title(title_right)
    axes[1].set_xlabel("X")
    axes[1].set_ylabel("Y")

    cbar = fig.colorbar(im1, ax=axes, shrink=0.9)
    cbar.set_label("Temperature")

    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"[INFO] Saved comparison figure: {out_png}")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "学習用粗データ(10x10)と学習用細データ(50x50)で格子ごと線形回帰を学習し、"
            "テスト用粗データ(10x10)を50x50に内挿後、その回帰式を適用して推定値を出力する"
        )
    )

    # 学習用
    parser.add_argument("--train_coarse_npz", required=True, help="学習用 粗い10x10データのnpz")
    parser.add_argument("--train_coarse_key", default=None, help="学習用粗データの配列キー")
    parser.add_argument("--train_fine_npz", required=True, help="学習用 細かい50x50データのnpz")
    parser.add_argument("--train_fine_key", default=None, help="学習用細データの配列キー")

    # テスト用
    parser.add_argument("--test_coarse_npz", required=True, help="テスト用 粗い10x10データのnpz")
    parser.add_argument("--test_coarse_key", default=None, help="テスト用粗データの配列キー")

    # 任意: テスト正解データ（比較図や評価用）
    parser.add_argument("--test_fine_npz", default="", help="テスト用 細かい50x50データのnpz（任意）")
    parser.add_argument("--test_fine_key", default=None, help="テスト用細データの配列キー")

    parser.add_argument("--out_npz", required=True, help="出力npzパス")
    parser.add_argument("--plot_png", default="", help="比較図PNGの出力先（test_fine_npz指定時のみ有効）")
    parser.add_argument("--plot_cmap", default="viridis", help="比較図のカラーマップ")

    args = parser.parse_args()

    # ===== 入力 =====
    train_coarse = load_npz_array(Path(args.train_coarse_npz), args.train_coarse_key)
    train_fine = load_npz_array(Path(args.train_fine_npz), args.train_fine_key)
    test_coarse = load_npz_array(Path(args.test_coarse_npz), args.test_coarse_key)

    train_coarse = normalize_array_shape(train_coarse, (10, 10), "train_coarse")
    train_fine = normalize_array_shape(train_fine, (50, 50), "train_fine")
    test_coarse = normalize_array_shape(test_coarse, (10, 10), "test_coarse")

    if train_coarse.shape[0] != train_fine.shape[0]:
        raise ValueError(
            f"学習データのTが一致しません: "
            f"train_coarse T={train_coarse.shape[0]}, train_fine T={train_fine.shape[0]}"
        )

    test_fine = None
    if args.test_fine_npz:
        test_fine = load_npz_array(Path(args.test_fine_npz), args.test_fine_key)
        test_fine = normalize_array_shape(test_fine, (50, 50), "test_fine")

        if test_coarse.shape[0] != test_fine.shape[0]:
            raise ValueError(
                f"テストデータのTが一致しません: "
                f"test_coarse T={test_coarse.shape[0]}, test_fine T={test_fine.shape[0]}"
            )

    print(f"[INFO] Train samples T = {train_coarse.shape[0]}")
    print(f"[INFO] Test  samples T = {test_coarse.shape[0]}")

    # ===== 10->50 内挿 =====
    My = build_linear_interp_matrix(10, 50)     # (50,10)
    Mx = build_linear_interp_matrix(10, 50).T   # (10,50)

    print("[INFO] Upsampling train coarse 10x10 -> 50x50")
    train_coarse50 = upsample_10to50_bilinear(train_coarse.astype(np.float32, copy=False), My, Mx)

    print("[INFO] Learning per-grid linear regression on training data")
    a, b, n, r2 = per_grid_linear_regression(
        train_coarse50,
        train_fine.astype(np.float32, copy=False)
    )

    print("[INFO] Upsampling test coarse 10x10 -> 50x50")
    test_coarse50 = upsample_10to50_bilinear(test_coarse.astype(np.float32, copy=False), My, Mx)

    print("[INFO] Applying learned regression to test coarse50")
    pred_test = apply_regression(test_coarse50, a, b)

    # ===== 保存 =====
    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Save npz: {out_path}")
    np.savez_compressed(out_path, pred_test=pred_test)

    # ===== 任意: 比較図 =====
    if args.plot_png:
        if test_fine is None:
            print("[WARN] --plot_png が指定されましたが、--test_fine_npz が無いため比較図は作成しません。")
        else:
            plot_side_by_side_first_timestep(
                fine=test_fine.astype(np.float32, copy=False),
                pred=pred_test,
                out_png=Path(args.plot_png),
                title_left="Test fine original (t=0)",
                title_right="Test estimate (t=0)",
                cmap=args.plot_cmap
            )

    print("[DONE]")


if __name__ == "__main__":
    main()
