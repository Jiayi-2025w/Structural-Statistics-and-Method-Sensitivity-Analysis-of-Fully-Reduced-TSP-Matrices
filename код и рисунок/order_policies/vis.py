import os
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
OP_DIR = BASE_DIR / "OrderPolicies"

RESULTS_CSV = OP_DIR / "order_policies_results.csv"
SUMMARY_CSV = OP_DIR / "order_policies_summary.csv"

FIG_DIR = OP_DIR / "figs"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 选择要做盒图对比的 N（存在则绘制，不存在则跳过）
SELECTED_N_LIST = [100, 1000, 10000]

# 图片尺寸与 DPI
FIGSIZE = (7.5, 4.8)
DPI = 140

# 俄语/数学风格标签（DejaVu 支持西里尔字母，通常不需额外字体）
LABELS = {
    "mean_ci_title": "Среднее число нулей (с 95% ДИ)",
    "variance_title": "Дисперсия числа нулей",
    "runtime_title": "Время выполнения (медиана и IQR)",
    "box_title": "Распределение Z_N по стратегиям при N={N}",
    "x_N": "N",
    "y_zeros": "Z_N",
    "y_mean": "Среднее Z_N",
    "y_var": "Дисперсия Z_N",
    "y_time": "Время (сек)",
    "policy": "Стратегия",
}

# -------------------- 工具函数 --------------------
def read_data():
    if not RESULTS_CSV.exists():
        raise FileNotFoundError(f"未找到 {RESULTS_CSV}")
    if not SUMMARY_CSV.exists():
        raise FileNotFoundError(f"未找到 {SUMMARY_CSV}")

    df_res = pd.read_csv(RESULTS_CSV)
    df_sum = pd.read_csv(SUMMARY_CSV)

    # 基本列检查
    need_cols_res = {"N", "matrix_id", "policy", "zeros", "time"}
    need_cols_sum = {"N", "policy", "count", "mean", "var", "std", "min", "max"}
    if not need_cols_res.issubset(df_res.columns):
        raise ValueError(f"{RESULTS_CSV.name} 缺少列: {need_cols_res - set(df_res.columns)}")
    if not need_cols_sum.issubset(df_sum.columns):
        raise ValueError(f"{SUMMARY_CSV.name} 缺少列: {need_cols_sum - set(df_sum.columns)}")

    # 类型清理
    for c in ["N", "count"]:
        if c in df_sum.columns:
            df_sum[c] = pd.to_numeric(df_sum[c], errors="coerce")
    df_sum = df_sum.dropna(subset=["N", "count"])
    df_sum["N"] = df_sum["N"].astype(int)

    # 计算 95% CI
    df_sum["se"] = df_sum["std"] / np.sqrt(df_sum["count"].clip(lower=1))
    df_sum["ci_low"] = df_sum["mean"] - 1.96 * df_sum["se"]
    df_sum["ci_high"] = df_sum["mean"] + 1.96 * df_sum["se"]

    # 运行时间的聚合：按 N, policy 求 median, q25, q75
    g = df_res.groupby(["N", "policy"])["time"]
    df_time = g.median().rename("time_med").reset_index()
    df_time["time_q25"] = g.quantile(0.25).values
    df_time["time_q75"] = g.quantile(0.75).values

    # 策略排序（按总体均值从高到低，便于图例一致）
    pol_order = (
        df_sum.groupby("policy")["mean"]
        .mean()
        .sort_values(ascending=False)
        .index.tolist()
    )
    return df_res, df_sum, df_time, pol_order


def plot_mean_ci(df_sum, pol_order):
    plt.figure(figsize=FIGSIZE, dpi=DPI)
    for pol in pol_order:
        sub = df_sum[df_sum["policy"] == pol].sort_values("N")
        if sub.empty:
            continue
        N = sub["N"].values
        mean = sub["mean"].values
        lo = sub["ci_low"].values
        hi = sub["ci_high"].values
        plt.plot(N, mean, label=pol, linewidth=1.8)
        plt.fill_between(N, lo, hi, alpha=0.18)

    plt.title(LABELS["mean_ci_title"])
    plt.xlabel(LABELS["x_N"])
    plt.ylabel(LABELS["y_mean"])
    plt.grid(True, alpha=0.3)
    plt.legend(title=LABELS["policy"], ncol=2, fontsize=9)
    out = FIG_DIR / "mean_ci_by_policy.png"
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    print(f"[保存] {out}")


def plot_variance(df_sum, pol_order):
    plt.figure(figsize=FIGSIZE, dpi=DPI)
    for pol in pol_order:
        sub = df_sum[df_sum["policy"] == pol].sort_values("N")
        if sub.empty:
            continue
        plt.plot(sub["N"], sub["var"], label=pol, linewidth=1.8)

    plt.title(LABELS["variance_title"])
    plt.xlabel(LABELS["x_N"])
    plt.ylabel(LABELS["y_var"])
    plt.grid(True, alpha=0.3)
    plt.legend(title=LABELS["policy"], ncol=2, fontsize=9)
    out = FIG_DIR / "variance_by_policy.png"
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    print(f"[保存] {out}")


def plot_time(df_time, pol_order):
    plt.figure(figsize=FIGSIZE, dpi=DPI)
    for pol in pol_order:
        sub = df_time[df_time["policy"] == pol].sort_values("N")
        if sub.empty:
            continue
        N = sub["N"].values
        med = sub["time_med"].values
        q25 = sub["time_q25"].values
        q75 = sub["time_q75"].values
        plt.plot(N, med, label=pol, linewidth=1.8)
        plt.fill_between(N, q25, q75, alpha=0.18)

    plt.title(LABELS["runtime_title"])
    plt.xlabel(LABELS["x_N"])
    plt.ylabel(LABELS["y_time"])
    plt.grid(True, alpha=0.3)
    plt.legend(title=LABELS["policy"], ncol=2, fontsize=9)
    out = FIG_DIR / "runtime_by_policy.png"
    plt.tight_layout()
    plt.savefig(out)
    plt.close()
    print(f"[保存] {out}")


def plot_box_for_selected_N(df_res, pol_order, selected_n_list):
    for Nval in selected_n_list:
        sub = df_res[df_res["N"] == Nval]
        if sub.empty:
            warnings.warn(f"N={Nval} 在 results 表中不存在，跳过盒图。")
            continue

        # 以策略顺序对齐
        data = [sub[sub["policy"] == pol]["zeros"].values for pol in pol_order if pol in sub["policy"].unique()]
        labels = [pol for pol in pol_order if pol in sub["policy"].unique()]
        if not data:
            warnings.warn(f"N={Nval} 没有可用策略数据，跳过。")
            continue

        plt.figure(figsize=FIGSIZE, dpi=DPI)
        bp = plt.boxplot(
            data,
            labels=labels,
            patch_artist=True,
            showfliers=False  # 去除离群点提高整体可读性
        )
        # 轻微着色
        for patch in bp['boxes']:
            patch.set_alpha(0.35)

        plt.title(LABELS["box_title"].format(N=Nval))
        plt.ylabel(LABELS["y_zeros"])
        plt.grid(axis="y", alpha=0.3)
        plt.xticks(rotation=20)
        out = FIG_DIR / f"box_zeros_policies_N{Nval}.png"
        plt.tight_layout()
        plt.savefig(out)
        plt.close()
        print(f"[保存] {out}")


def main():
    df_res, df_sum, df_time, pol_order = read_data()
    print(f"读入: {RESULTS_CSV.name}  ({len(df_res)} 行)")
    print(f"读入: {SUMMARY_CSV.name}  ({len(df_sum)} 行)")

    plot_mean_ci(df_sum, pol_order)
    plot_variance(df_sum, pol_order)
    plot_time(df_time, pol_order)
    plot_box_for_selected_N(df_res, pol_order, SELECTED_N_LIST)

    print(f"完成。所有图片已保存到: {FIG_DIR}")


if __name__ == "__main__":
    main()
