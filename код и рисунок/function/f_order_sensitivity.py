import os, hashlib, numpy as np, pandas as pd, matplotlib.pyplot as plt
from function.a_data import generate_random_matrix
from function.c_counts import count_zeros

def reduce_random_interleaved_trace(A, seed=None, trace=False):
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    ops = [('R', i) for i in range(n)] + [('C', j) for j in range(n)]
    rng.shuffle(ops)
    zt = []
    for typ, idx in ops:
        if typ == 'R':
            m = A[idx, :].min()
            A[idx, :] -= m
        else:
            m = A[:, idx].min()
            A[:, idx] -= m
        if trace:
            zt.append(count_zeros(A))
    return A, ops, (np.array(zt) if trace else None)

def seed_from(*tags):
    h = hashlib.sha256("|".join(map(str, tags)).encode()).hexdigest()
    return int(h[:16], 16) % (2**32 - 1)

def repeats_for(n):
    if n <= 50: return 200, 100
    if n <= 100: return 120, 60
    if n <= 300: return 80, 30
    if n <= 1000: return 40, 20
    if n <= 3000: return 16, 10
    return 8, 6

def n_list():
    base = list(range(1, 101))
    ext = [150,200,300,400,500,600,800,1000,1500,2000,3000,4000,5000,7000,8000,10000]
    return base + ext

def simulate_orders(n, K, dtype, base_seed, trace_max_n):
    m, o = repeats_for(n)
    rows = []
    trace_flag = (n <= trace_max_n)
    for mid in range(m):
        A = generate_random_matrix(n=n, K=K, seed=seed_from(base_seed,"mat",n,mid), dtype=dtype)
        for oid in range(o):
            B = A.copy()
            _, ops, zt = reduce_random_interleaved_trace(B, seed=seed_from(base_seed,"ord",n,mid,oid), trace=trace_flag)
            z = count_zeros(B)
            if trace_flag:
                d = np.diff(np.concatenate(([0], zt)))
                t = np.array([1 if op[0]=='R' else 0 for op in ops])
                mean_dR = d[t==1].mean() if (t==1).any() else np.nan
                mean_dC = d[t==0].mean() if (t==0).any() else np.nan
            else:
                mean_dR = np.nan
                mean_dC = np.nan
            rows.append({"N":n,"matrix_id":mid,"order_id":oid,"zeros":int(z),"mean_dR":mean_dR,"mean_dC":mean_dC})
    return pd.DataFrame(rows)

def matrix_stats(df_orders):
    g = df_orders.groupby(["N","matrix_id"])
    s = g.agg(
        orders=("order_id","count"),
        mean_over_orders=("zeros","mean"),
        var_over_orders=("zeros","var"),
        std_over_orders=("zeros","std"),
        mean_dR=("mean_dR","mean"),
        mean_dC=("mean_dC","mean"),
    ).reset_index()
    return s

def var_decomposition(df_orders, df_mats):
    rows = []
    for n, df_n in df_orders.groupby("N"):
        v_tot = df_n["zeros"].var(ddof=1)
        df_mn = df_mats[df_mats["N"]==n].dropna(subset=["var_over_orders"])
        if len(df_mn)==0:
            continue
        w = (df_mn["orders"]-1).clip(lower=1)
        v_ord = (w * df_mn["var_over_orders"]).sum() / w.sum()
        v_mat = df_mn["mean_over_orders"].var(ddof=1)
        rows.append({
            "N": n,
            "matrices": df_mn["matrix_id"].nunique(),
            "orders_avg": df_mn["orders"].mean(),
            "var_total": v_tot,
            "var_order": v_ord,
            "var_matrix": v_mat,
            "share_order": v_ord / v_tot if v_tot>0 else np.nan,
            "share_matrix": v_mat / v_tot if v_tot>0 else np.nan
        })
    return pd.DataFrame(rows).sort_values("N").reset_index(drop=True)

def plot_var_decomposition(df_decomp, outdir):
    os.makedirs(outdir, exist_ok=True)
    x = df_decomp["N"].values
    plt.figure()
    plt.plot(x, df_decomp["var_total"].values, label="total")
    plt.plot(x, df_decomp["var_order"].values, label="order")
    plt.plot(x, df_decomp["var_matrix"].values, label="matrix")
    plt.xlabel("N"); plt.ylabel("variance")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(outdir,"order_var_components.png"), dpi=150)
    plt.close()

def plot_var_shares(df_decomp, outdir):
    os.makedirs(outdir, exist_ok=True)
    x = df_decomp["N"].values
    plt.figure()
    plt.plot(x, df_decomp["share_order"].values, label="order share")
    plt.plot(x, df_decomp["share_matrix"].values, label="matrix share")
    plt.xlabel("N"); plt.ylabel("share")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(outdir,"order_var_shares.png"), dpi=150)
    plt.close()

def plot_step_increments(df_mats, outdir):
    os.makedirs(outdir, exist_ok=True)
    x = df_mats.groupby("N")[["mean_dR","mean_dC"]].mean().reset_index()
    plt.figure()
    plt.plot(x["N"], x["mean_dR"], label="avg Δ zeros per R-step")
    plt.plot(x["N"], x["mean_dC"], label="avg Δ zeros per C-step")
    plt.xlabel("N"); plt.ylabel("avg increment")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(outdir,"avg_step_increments.png"), dpi=150)
    plt.close()
