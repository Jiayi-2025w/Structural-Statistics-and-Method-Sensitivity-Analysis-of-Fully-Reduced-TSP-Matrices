import numpy as np
from function.c_counts import count_zeros

def _row_stats(X):
    rmin = X.min(axis=1)
    m = (X == rmin[:, None]).sum(axis=1)
    r = (X == 0).sum(axis=1)
    return rmin, m, r

def _col_stats(X):
    cmin = X.min(axis=0)
    n = (X == cmin[None, :]).sum(axis=0)
    c = (X == 0).sum(axis=0)
    return cmin, n, c

def _apply_R(X, i):
    X[i, :] -= X[i, :].min()

def _apply_C(X, j):
    X[:, j] -= X[:, j].min()

def _choose_max_delta(X, rows, cols, rng):
    _, m, r = _row_stats(X)
    _, n, c = _col_stats(X)
    dR = np.maximum(m - r, 0)
    dC = np.maximum(n - c, 0)
    if len(rows) and len(cols):
        vR = dR[list(rows)].max() if len(rows) else -1
        vC = dC[list(cols)].max() if len(cols) else -1
        if vR > vC:
            I = np.array(list(rows))[np.where(dR[list(rows)] == vR)[0]]
            return ("R", int(rng.choice(I)))
        elif vC > vR:
            J = np.array(list(cols))[np.where(dC[list(cols)] == vC)[0]]
            return ("C", int(rng.choice(J)))
        else:
            ops = []
            if len(rows):
                I = np.array(list(rows))[np.where(dR[list(rows)] == vR)[0]]
                ops += [("R", int(i)) for i in I]
            if len(cols):
                J = np.array(list(cols))[np.where(dC[list(cols)] == vC)[0]]
                ops += [("C", int(j)) for j in J]
            return ops[int(rng.integers(len(ops)))]
    if len(rows):
        vR = dR[list(rows)].max()
        I = np.array(list(rows))[np.where(dR[list(rows)] == vR)[0]]
        return ("R", int(rng.choice(I)))
    J = np.array(list(cols))
    vC = dC[J].max()
    JJ = J[np.where(dC[J] == vC)[0]]
    return ("C", int(rng.choice(JJ)))

def _choose_soft_delta(X, rows, cols, rng, tau):
    _, m, r = _row_stats(X)
    _, n, c = _col_stats(X)
    dR = np.maximum(m - r, 0).astype(float)
    dC = np.maximum(n - c, 0).astype(float)
    ops = []
    vals = []
    for i in rows:
        ops.append(("R", int(i)))
        vals.append(dR[i])
    for j in cols:
        ops.append(("C", int(j)))
        vals.append(dC[j])
    v = np.array(vals, dtype=float)
    if np.all(v == 0):
        k = int(rng.integers(len(ops)))
        return ops[k]
    p = np.exp(v / max(tau, 1e-9))
    p = p / p.sum()
    k = int(rng.choice(len(ops), p=p))
    return ops[k]

def _choose_scarcity(X, rows, cols, rng):
    _, _, r = _row_stats(X)
    _, _, c = _col_stats(X)
    if len(rows) == 0:
        J = np.array(list(cols))
        cmin = c[J].min()
        JJ = J[np.where(c[J] == cmin)[0]]
        return ("C", int(rng.choice(JJ)))
    if len(cols) == 0:
        I = np.array(list(rows))
        rmin = r[I].min()
        II = I[np.where(r[I] == rmin)[0]]
        return ("R", int(rng.choice(II)))
    I = np.array(list(rows))
    J = np.array(list(cols))
    rmin = r[I].min()
    cmin = c[J].min()
    if rmin < cmin:
        II = I[np.where(r[I] == rmin)[0]]
        _, m, r2 = _row_stats(X)
        dR = np.maximum(m - r2, 0)
        v = dR[II]
        II = II[np.where(v == v.max())[0]]
        return ("R", int(rng.choice(II)))
    elif cmin < rmin:
        JJ = J[np.where(c[J] == cmin)[0]]
        _, n, c2 = _col_stats(X)
        dC = np.maximum(n - c2, 0)
        v = dC[JJ]
        JJ = JJ[np.where(v == v.max())[0]]
        return ("C", int(rng.choice(JJ)))
    else:
        _, m, r2 = _row_stats(X)
        dR = np.maximum(m - r2, 0)
        _, n, c2 = _col_stats(X)
        dC = np.maximum(n - c2, 0)
        II = I[np.where(r[I] == rmin)[0]]
        JJ = J[np.where(c[J] == cmin)[0]]
        vR = dR[II].max() if len(II) else -1
        vC = dC[JJ].max() if len(JJ) else -1
        if vR > vC and len(II):
            II = II[np.where(dR[II] == vR)[0]]
            return ("R", int(rng.choice(II)))
        if vC > vR and len(JJ):
            JJ = JJ[np.where(dC[JJ] == vC)[0]]
            return ("C", int(rng.choice(JJ)))
        ops = [("R", int(i)) for i in II] + [("C", int(j)) for j in JJ]
        return ops[int(rng.integers(len(ops)))]

def _choose_alt_delta(X, rows, cols, rng, next_type):
    if next_type == "R" and len(rows):
        _, m, r = _row_stats(X)
        dR = np.maximum(m - r, 0)
        I = np.array(list(rows))
        v = dR[I].max()
        II = I[np.where(dR[I] == v)[0]]
        return ("R", int(rng.choice(II)))
    if next_type == "C" and len(cols):
        _, n, c = _col_stats(X)
        dC = np.maximum(n - c, 0)
        J = np.array(list(cols))
        v = dC[J].max()
        JJ = J[np.where(dC[J] == v)[0]]
        return ("C", int(rng.choice(JJ)))
    if len(rows):
        return ("R", int(np.array(list(rows))[int(rng.integers(len(rows)))]))
    return ("C", int(np.array(list(cols))[int(rng.integers(len(cols)))]))

def zeros_after_full_reduction_policy(A, policy="max_delta", seed=None, tau=1.0, alt_first="R"):
    rng = np.random.default_rng(seed)
    X = A
    n = X.shape[0]
    rows = set(range(n))
    cols = set(range(n))
    next_type = alt_first
    for _ in range(2*n):
        if policy == "max_delta":
            typ, idx = _choose_max_delta(X, rows, cols, rng)
        elif policy == "soft_delta":
            typ, idx = _choose_soft_delta(X, rows, cols, rng, tau)
        elif policy == "scarcity":
            typ, idx = _choose_scarcity(X, rows, cols, rng)
        elif policy == "alt_delta":
            typ, idx = _choose_alt_delta(X, rows, cols, rng, next_type)
            next_type = ("C" if next_type == "R" else "R")
        elif policy == "random":
            if len(rows) and len(cols):
                if rng.random() < 0.5:
                    typ, idx = ("R", int(rng.choice(list(rows))))
                else:
                    typ, idx = ("C", int(rng.choice(list(cols))))
            elif len(rows):
                typ, idx = ("R", int(rng.choice(list(rows))))
            else:
                typ, idx = ("C", int(rng.choice(list(cols))))
        else:
            typ, idx = _choose_max_delta(X, rows, cols, rng)
        if typ == "R":
            _apply_R(X, idx)
            rows.discard(idx)
        else:
            _apply_C(X, idx)
            cols.discard(idx)
    return int(count_zeros(X))
