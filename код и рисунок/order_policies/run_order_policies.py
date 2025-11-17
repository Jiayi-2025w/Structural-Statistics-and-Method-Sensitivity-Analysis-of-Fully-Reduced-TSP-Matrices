import os, sys, hashlib, time, numpy as np, pandas as pd, tqdm
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
if ROOT_DIR not in sys.path: sys.path.insert(0, ROOT_DIR)

from function.a_data import generate_random_matrix
from function.g_order_policies import zeros_after_full_reduction_policy

K = 999
DTYPE = np.int16
BASE_SEED = 20250817
POLICIES = [("random", {}), ("max_delta", {}), ("soft_delta", {"tau":0.75}), ("scarcity", {}), ("alt_delta", {"alt_first":"R"})]

def seed_from(*tags):
    h = hashlib.sha256("|".join(map(str, tags)).encode()).hexdigest()
    return int(h[:16], 16) % (2**32 - 1)

def n_list():
    base = list(range(1, 101))
    ext = [150,200,300,400,500,600,800,1000,1500,2000,3000,4000,5000,7000,8000,10000]
    return base + ext

def repeats_for(n):
    if n <= 50: return 150
    if n <= 100: return 20
    if n <= 300: return 30
    if n <= 1000: return 10
    if n <= 3000: return 5
    return 1

OUT_DIR = os.path.join(THIS_DIR, "OrderPolicies")
ORDERS_CSV = os.path.join(OUT_DIR, "order_policies_results.csv")
SUMMARY_CSV = os.path.join(OUT_DIR, "order_policies_summary.csv")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for n in tqdm.tqdm(n_list(), desc="policies", dynamic_ncols=True):
        M = repeats_for(n)
        mats = []
        for mid in range(M):
            A = generate_random_matrix(n=n, K=K, seed=seed_from(BASE_SEED,"mat",n,mid), dtype=DTYPE)
            mats.append(A)
        for mid, A in enumerate(mats):
            for pol, args in POLICIES:
                B = A.copy()
                t0 = time.perf_counter()
                z = zeros_after_full_reduction_policy(B, policy=pol, seed=seed_from(BASE_SEED,"ord",n,mid,pol), **args)
                t1 = time.perf_counter()
                rows.append({"N":n,"matrix_id":mid,"policy":pol,"zeros":int(z),"time":t1-t0})
    df = pd.DataFrame(rows)
    df.to_csv(ORDERS_CSV, index=False)
    g = df.groupby(["N","policy"])["zeros"]
    s = pd.DataFrame({
        "N": g.count().index.get_level_values(0).values,
        "policy": g.count().index.get_level_values(1).values,
        "count": g.count().values,
        "mean": g.mean().values,
        "var": g.var(ddof=1).values,
        "std": g.std(ddof=1).values,
        "min": g.min().values,
        "max": g.max().values
    }).sort_values(["N","policy"]).reset_index(drop=True)
    s.to_csv(SUMMARY_CSV, index=False)

if __name__ == "__main__":
    main()
