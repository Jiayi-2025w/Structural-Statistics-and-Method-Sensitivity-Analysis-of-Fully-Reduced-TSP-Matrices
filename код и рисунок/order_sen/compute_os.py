import os, sys, numpy as np, pandas as pd, tqdm
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(THIS_DIR)
if ROOT_DIR not in sys.path: sys.path.insert(0, ROOT_DIR)

from function.f_order_sensitivity import n_list, simulate_orders, matrix_stats, var_decomposition, plot_var_decomposition, plot_var_shares, plot_step_increments

K = 999
DTYPE = np.int16
BASE_SEED = 20250816
TRACE_MAX_N = 800

OUT_DIR = os.path.joi(THIS_DIR, "OrderSensitivity")
ORDERS_CSV = os.path.join(OUT_DIR, "orders_records.csv")
MATS_CSV = os.path.join(OUT_DIR, "matrix_order_stats.csv")
DECOMP_CSV = os.path.join(OUT_DIR, "var_decomposition.csv")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    parts = []
    for n in tqdm.tqdm(n_list(), desc="order sensitivity", dynamic_ncols=True):
        parts.append(simulate_orders(n, K, DTYPE, BASE_SEED, TRACE_MAX_N))
    df_orders = pd.concat(parts, ignore_index=True)
    df_orders.to_csv(ORDERS_CSV, index=False)
    df_mats = matrix_stats(df_orders)
    df_mats.to_csv(MATS_CSV, index=False)
    df_decomp = var_decomposition(df_orders, df_mats)
    df_decomp.to_csv(DECOMP_CSV, index=False)
    plot_var_decomposition(df_decomp, OUT_DIR)
    plot_var_shares(df_decomp, OUT_DIR)
    plot_step_increments(df_mats, OUT_DIR)

if __name__ == "__main__":
    main()
