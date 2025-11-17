import numpy as np

def count_zeros(A):
    return int((A==0).sum())

def zeros_per_row(mask):
    return mask.sum(axis=1)

def zeros_per_col(mask):
    return mask.sum(axis=0)

def empty_columns_after_row_reduction(zero_mask_row):
    c = zeros_per_col(zero_mask_row)
    idx = np.where(c==0)[0]
    return int(idx.size), idx
