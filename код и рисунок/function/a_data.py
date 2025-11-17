import numpy as np

def generate_random_matrix(n, K, seed=None, dtype=np.int64):
    rng = np.random.default_rng(seed)
    return rng.integers(1, K+1, size=(n,n), dtype=dtype)

