from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "DataN_100to10000"
RES_CSV = DATA_DIR / "zn_results_100_10000.csv"
SUM_CSV = DATA_DIR / "zn_summary_100_10000.csv"
FIG_DIR = DATA_DIR / "figs_extra"
FIG_DIR.mkdir(parents=True, exist_ok=True)

K = 999
SELECTED_N = [100, 1000, 10000]
FIGSIZE = (7.6, 4.8)
DPI = 140

def load_data():
    if not RES_CSV.exists():
        raise FileNotFoundError(f"未找到 {RES_CSV}")
    if not SUM_CSV.exists():
        raise FileNotFoundError(f"未找到 {SUM_CSV}")
    df_res = pd.read_csv(RES_CSV)
    df_sum = pd.read_csv(SUM_CSV)
    if "se" not in df_sum.columns:
        df_sum["se"] = df_sum["std"] / np.sqrt(df_sum["count"].clip(lower=1))
    if "ci95_halfwidth" not in df_sum.columns:
        df_sum["ci95_halfwidth"] = 1.96 * df_sum["se"]
    df_sum = df_sum.sort_values("N").reset_index(drop=True)
    return df_res, df_sum

def m_approx_piecewise(N):
    return np.minimum(1.0 + (N - 1.0) / K, N / K)

def theory_curves(df_sum):
    N = df_sum["N"].values.astype(float)
    m = m_approx_piecewise(N)
    mean_th = N * m + N * np.exp(-m)
    var_th = N * m + N * np.exp(-m) * (1 - np.exp(-m))
    bench = (N ** 2) / K
    return N, m, mean_th, var_th, bench

def var_decomposition(df_res):
    rows = []
    for n, gN in df_res.groupby("N"):
        by_mat = list(gN.groupby("matrix_id"))
        if not by_mat:
            continue
        s_within = []
        zbar_list = []
        for mid, gM in by_mat:
            z = gM["zeros"].to_numpy(dtype=float)
            if z.size < 2:
                s_within.append(0.0)
                zbar_list.append(z.mean())
            else:
                s_within.append(float(np.var(z, ddof=1)))
                zbar_list.append(float(np.mean(z)))
        s_within = np.array(s_within, dtype=float)
        zbar = np.array(zbar_list, dtype=float)
        m = len(zbar)
        var_order = float(np.mean(s_within)) if m > 0 else np.nan
        var_matrix = float(np.var(zbar, ddof=1)) if m > 1 else np.nan
        var_total = float(np.var(gN["zeros"].values.astype(float), ddof=1)) if gN.shape[0] > 1 else np.nan
        share_order = var_order / var_total if var_total > 0 else np.nan
        share_matrix = var_matrix / var_total if var_total > 0 else np.nan
        rows.append(dict(N=int(n), var_order=var_order, var_matrix=var_matrix,
                         var_total=var_total, share_order=share_order, share_matrix=share_matrix))
    return pd.DataFrame(rows).sort_values("N").reset_index(drop=True)

def plot_mean_with_ci_and_theory(df_sum, N, mean_th, bench):
    x = df_sum["N"].values
    y = df_sum["mean"].values
    ci = df_sum["ci95_halfwidth"].values
    plt.figure(figsize=FIGSIZE, dpi=DPI)
    plt.plot(x, y, marker="o", linewidth=1.6, label="Среднее $\\hat\\mu_N$")
    plt.fill_between(x, y - ci, y + ci, alpha=0.20, label="95% ДИ")
    plt.plot(N, bench, linestyle="--", linewidth=1.4, label="$N^2/K$ (контроль)")
    plt.plot(N, mean_th, linestyle=":", linewidth=1.6, label="Оценка $N m + N e^{-m}$")
    plt.title("Среднее $Z_N$ по $N$ (с теор. кривыми)")
    plt.xlabel("N")
    plt.ylabel("$\\mathbb{E}[Z_N]$ (оценка)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    out = FIG_DIR / "mean_ci_with_theory.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[保存] {out}")

def plot_mean_scaled(df_sum, bench):
    x = df_sum["N"].values
    y = df_sum["mean"].values
    ratio = y / bench[: len(y)]
    ci = df_sum["ci95_halfwidth"].values / bench[: len(y)]
    plt.figure(figsize=FIGSIZE, dpi=DPI)
    plt.plot(x, ratio, marker="o", linewidth=1.6, label="$\\hat\\mu_N/(N^2/K)$")
    plt.fill_between(x, ratio - ci, ratio + ci, alpha=0.20, label="95% ДИ (норм.)")
    plt.axhline(1.0, linestyle="--", linewidth=1.2)
    plt.title("Нормированное среднее: $\\hat\\mu_N/(N^2/K)$")
    plt.xlabel("N"); plt.ylabel("Отн. уровень")
    plt.grid(True, alpha=0.3); plt.legend()
    out = FIG_DIR / "mean_scaled_by_N2_over_K.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[保存] {out}")

def plot_var_with_theory(df_sum, N, var_th, bench):
    x = df_sum["N"].values
    v = df_sum["var"].values
    plt.figure(figsize=FIGSIZE, dpi=DPI)
    plt.plot(x, v, marker="s", linewidth=1.6, label="Дисперсия $\\hat\\sigma_N^2$")
    plt.plot(N, bench, linestyle="--", linewidth=1.4, label="$N^2/K$ (контроль)")
    plt.plot(N, var_th, linestyle=":", linewidth=1.6, label="Оценка $N m + N e^{-m}(1-e^{-m})$")
    plt.title("Дисперсия $Z_N$ по $N$ (с теор. кривыми)")
    plt.xlabel("N"); plt.ylabel("$\\operatorname{Var}(Z_N)$ (оценка)")
    plt.grid(True, alpha=0.3); plt.legend()
    out = FIG_DIR / "variance_with_theory.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[保存] {out}")

def plot_var_decomposition(df_dec):
    x = df_dec["N"].values
    vo = df_dec["var_order"].values
    vm = df_dec["var_matrix"].values
    vt = df_dec["var_total"].values
    plt.figure(figsize=FIGSIZE, dpi=DPI)
    plt.plot(x, vo, marker=".", linewidth=1.6, label="Вклад порядка")
    plt.plot(x, vm, marker=".", linewidth=1.6, label="Вклад матрицы")
    plt.plot(x, vt, linestyle="--", linewidth=1.2, label="Итоговая дисперсия")
    plt.title("Разложение дисперсии: порядок vs матрица")
    plt.xlabel("N"); plt.ylabel("Дисперсия")
    plt.grid(True, alpha=0.3); plt.legend()
    out = FIG_DIR / "variance_decomposition.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[保存] {out}")

def plot_var_shares(df_dec):
    x = df_dec["N"].values
    so = df_dec["share_order"].values
    sm = df_dec["share_matrix"].values
    plt.figure(figsize=FIGSIZE, dpi=DPI)
    plt.plot(x, so, marker="o", linewidth=1.6, label="Доля порядка")
    plt.plot(x, sm, marker="o", linewidth=1.6, label="Доля матрицы")
    plt.title("Доли дисперсии: порядок и матрица")
    plt.xlabel("N"); plt.ylabel("Доля")
    plt.grid(True, alpha=0.3); plt.legend(loc="best")
    out = FIG_DIR / "variance_shares.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[保存] {out}")

def plot_box_by_N(df_res, Ns):
    for Nval in Ns:
        sub = df_res[df_res["N"] == Nval]
        if sub.empty:
            warnings.warn(f"N={Nval} 不存在于结果表中，跳过盒图。")
            continue
        plt.figure(figsize=FIGSIZE, dpi=DPI)
        plt.boxplot(sub["zeros"].values, labels=[f"N={Nval}"], patch_artist=True, showfliers=False)
        plt.ylabel("$Z_N$")
        plt.title(f"Распределение $Z_N$ при N={Nval}")
        plt.grid(axis="y", alpha=0.3)
        out = FIG_DIR / f"box_overall_N{Nval}.png"
        plt.tight_layout(); plt.savefig(out); plt.close()
        print(f"[保存] {out}")

def plot_loglog_slope(df_sum):
    x = df_sum["N"].values.astype(float)
    y = df_sum["mean"].values.astype(float)
    lx = np.log(x); ly = np.log(y)
    slope = np.empty_like(lx); slope[:] = np.nan
    for i in range(1, len(x)-1):
        slope[i] = (ly[i+1] - ly[i-1]) / (lx[i+1] - lx[i-1])
    plt.figure(figsize=FIGSIZE, dpi=DPI)
    plt.plot(x, slope, marker=".", linewidth=1.6)
    plt.axhline(1.0, linestyle="--", linewidth=1.2)
    plt.axhline(2.0, linestyle="--", linewidth=1.2)
    plt.title("Лог-лог наклон средней: переход к масштабу ~2")
    plt.xlabel("N"); plt.ylabel("наклон d log μ / d log N")
    plt.grid(True, alpha=0.3)
    out = FIG_DIR / "loglog_slope_mean.png"
    plt.tight_layout(); plt.savefig(out); plt.close()
    print(f"[保存] {out}")

def main():
    df_res, df_sum = load_data()
    N, m, mean_th, var_th, bench = theory_curves(df_sum)
    df_dec = var_decomposition(df_res)
    aug = df_sum.merge(df_dec, on="N", how="left")
    aug["alpha"] = aug["N"] / K
    aug["m_approx"] = m_approx_piecewise(aug["N"].astype(float).values)
    aug["mean_theory1"] = N * m + N * np.exp(-m)   # 与上面 N 对齐
    aug["var_theory1"] = N * m + N * np.exp(-m) * (1 - np.exp(-m))
    aug["bench_N2_over_K"] = (aug["N"].astype(float).values ** 2) / K
    aug.to_csv(DATA_DIR / "augmented_summary.csv", index=False)
    print(f"[保存] {DATA_DIR / 'augmented_summary.csv'}")
    plot_mean_with_ci_and_theory(df_sum, N, mean_th, bench)
    plot_mean_scaled(df_sum, bench)
    plot_var_with_theory(df_sum, N, var_th, bench)
    plot_var_decomposition(df_dec)
    plot_var_shares(df_dec)
    plot_box_by_N(df_res, SELECTED_N)
    plot_loglog_slope(df_sum)

    print(f"ALL DONE: {FIG_DIR}")

if __name__ == "__main__":
    main()
