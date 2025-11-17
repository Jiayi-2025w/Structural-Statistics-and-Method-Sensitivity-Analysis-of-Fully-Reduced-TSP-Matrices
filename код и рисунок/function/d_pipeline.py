import numpy as np
from function.c_counts import count_zeros

def _reduce_random_interleaved(A, seed=None):
    n = A.shape[0]
    rng = np.random.default_rng(seed)
    ops = [('R', i) for i in range(n)] + [('C', j) for j in range(n)]
    rng.shuffle(ops)
    for typ, idx in ops:
        if typ == 'R':
            m = A[idx, :].min()
            A[idx, :] -= m
        else:
            m = A[:, idx].min()
            A[:, idx] -= m
    return A

def zeros_after_full_reduction_random(A, seed=None):
    A = A.copy()
    _reduce_random_interleaved(A, seed=seed)
    return count_zeros(A)
