import os, sys, hashlib, numpy as np, pandas as pd, tqdm

THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
FUNCTION_DIR = os.path.join(ROOT_DIR, "function")
if ROOT_DIR not in sys.path: sys.path.insert(0, ROOT_DIR)
if FUNCTION_DIR not in sys.path: sys.path.insert(0, FUNCTION_DIR)

from function.a_data import generate_random_matrix
from function.d_pipeline import zeros_after_full_reduction_random
from function import e_vis

K = 999
DTYPE = np.int16
BASE_SEED = 20250816

N_VALUES = [100,150,200,300,500,700,1000,1500,2000,3000,5000,7500,10000]

OUTPUT_DIR = os.path.join(THIS_DIR, "DataN_100to10000")
RESULTS_CSV = os.path.join(OUTPUT_DIR, "zn_results_100_10000.csv")
SUMMARY_CSV = os.path.join(OUTPUT_DIR, "zn_summary_100_10000.csv")

REPEATS_DEFAULT = (30, 5)
REPEATS_MAP = {
    100:(40,10),150:(40,10),200:(40,10),300:(40,10),
    500:(30,5),700:(30,5),1000:(30,5),
    1500:(24,3),2000:(24,3),3000:(24,3),
    5000:(16,2),7500:(16,2),10000:(16,2)
}

def _ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def _seed(*tags):
    h = hashlib.sha256("|".join(map(str, tags)).encode()).hexdigest()
    return int(h[:16], 16) % (2**32 - 1)

def _sim_one_n(n, m, o):
    rows = []
    for mid in tqdm.tqdm(range(m), desc=f"n={n} | matrices", leave=False, dynamic_ncols=True):
        A = generate_random_matrix(n=n, K=K, seed=_seed(BASE_SEED, "mat", n, mid), dtype=DTYPE)
        for oid in range(o):
            z = zeros_after_full_reduction_random(A.copy(), seed=_seed(BASE_SEED, "ord", n, mid, oid))
            rows.append({"N": n, "matrix_id": mid, "order_id": oid, "zeros": int(z)})
    return pd.DataFrame(rows)

def _summary(df):
    g = df.groupby("N")["zeros"]
    s = pd.DataFrame({
        "N": g.count().index.values,
        "count": g.count().values,
        "mean": g.mean().values,
        "var": g.var(ddof=1).values,
        "std": g.std(ddof=1).values
    }).sort_values("N").reset_index(drop=True)
    s["se"] = s["std"] / np.sqrt(s["count"])
    s["ci95_halfwidth"] = 1.96 * s["se"]
    return s

def main():
    _ensure_dir(OUTPUT_DIR)
    parts = []
    for n in tqdm.tqdm(N_VALUES, desc="Sweep N (100–10000)", dynamic_ncols=True):
        m, o = REPEATS_MAP.get(n, REPEATS_DEFAULT)
        parts.append(_sim_one_n(n, m, o))
    df = pd.concat(parts, ignore_index=True)
    df.to_csv(RESULTS_CSV, index=False)
    s = _summary(df)
    s.to_csv(SUMMARY_CSV, index=False)
    e_vis.plot_mean_with_ci(summary_csv=SUMMARY_CSV, out_dir=OUTPUT_DIR)
    e_vis.plot_var(summary_csv=SUMMARY_CSV, out_dir=OUTPUT_DIR)

if __name__ == "__main__":
    main()
