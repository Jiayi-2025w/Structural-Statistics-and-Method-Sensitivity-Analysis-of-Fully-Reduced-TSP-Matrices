import numpy as np

def row_min(A):
    return A.min(axis=1)

def row_reduce(A):
    m = A.min(axis=1, keepdims=True)
    A -= m
    return A, (A==0)

def col_min(A):
    return A.min(axis=0)

def col_reduce(A):
    m = A.min(axis=0, keepdims=True)
    A -= m
    return A, (A==0)
