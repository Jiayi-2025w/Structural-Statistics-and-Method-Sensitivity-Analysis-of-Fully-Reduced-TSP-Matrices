# function/e_vis.py  — clean & unified
from __future__ import annotations
import os
from typing import Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _read_summary(summary_csv: str) -> pd.DataFrame:
    """
    读取并按 N 排序；若缺 se/ci95_halfwidth 字段则自动补齐。
    需要的列：N, mean, [std|var], count, [se], [ci95_halfwidth]
    """
    df = pd.read_csv(summary_csv).copy()
    if "N" not in df.columns or "mean" not in df.columns:
        raise ValueError("summary_csv 需要至少包含列: N, mean")
    df = df.sort_values("N").reset_index(drop=True)

    # 派生 se
    if "se" not in df.columns:
        if "std" in df.columns and "count" in df.columns:
            df["se"] = df["std"] / np.sqrt(df["count"].astype(float))
        elif "var" in df.columns and "count" in df.columns:
            df["se"] = np.sqrt(df["var"]) / np.sqrt(df["count"].astype(float))
        else:
            df["se"] = np.nan

    # 派生 95% CI 半宽
    if "ci95_halfwidth" not in df.columns:
        df["ci95_halfwidth"] = 1.96 * df["se"]

    return df


def plot_mean_with_ci(
    summary_csv: str,
    out_dir: str,
    *,
    filename: str = "mean_ci_vs_N.png",
    title: Optional[str] = None,
    rel_band: Optional[float] = 0.02  # 默认带上 ±5% 相对浮动带（三段统一）
) -> str:
    """
    画 E[Z_N] 的样本均值、95% CI 误差条，并可选画 ±r% 浮动带。
    """
    _ensure_dir(out_dir)
    df = _read_summary(summary_csv)

    x = df["N"].to_numpy()
    y = df["mean"].to_numpy()
    yerr = df["ci95_halfwidth"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.errorbar(x, y, yerr=yerr, fmt='-o', ms=4, lw=1.5, capsize=0)
    if rel_band is not None and rel_band > 0:
        lo = y * (1.0 - rel_band)
        hi = y * (1.0 + rel_band)
        ax.fill_between(x, lo, hi, alpha=0.15, label=f"±{int(rel_band*100)}% band")
        ax.legend()

    ax.set_xlabel("N")
    ax.set_ylabel("E[Z_N] (sample mean)")
    ax.set_title(title or "E[Z_N] vs N (with 95% CI)")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    out_path = os.path.join(out_dir, filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def plot_var(
    summary_csv: str,
    out_dir: str,
    *,
    filename: str = "var_vs_N.png",
    title: Optional[str] = None
) -> str:
    """
    画 Var[Z_N] 随 N 变化的曲线（统一文件名：var_vs_N.png）
    """
    _ensure_dir(out_dir)
    df = _read_summary(summary_csv)

    x = df["N"].to_numpy()
    y = df["var"].to_numpy()

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.plot(x, y, 's-')
    ax.set_xlabel("N")
    ax.set_ylabel("Var[Z_N] (sample variance)")
    ax.set_title(title or "Var[Z_N] vs N")
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()

    out_path = os.path.join(out_dir, filename)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
