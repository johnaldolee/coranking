"""Scalable estimation of R_NX(K) for large N.

Principle
---------
Q_NX(K) = (1/N) sum_i q_i(K),  q_i(K) = |N_K^X(i) ∩ N_K^Y(i)| / K.

1. Monte-Carlo: draw M rows i uniformly without replacement; the mean of the
   q_i(K) is an unbiased estimator of Q_NX(K). Since R_NX(K) is affine in
   Q_NX(K), the estimator of R_NX(K) is unbiased as well.
2. Per-row binning: for a grid K_1 < ... < K_B, compute the thresholds
   t_b (K_b-th smallest distance in the row) by selection (np.partition),
   assign each j the smallest b such that d_ij <= t_b; then
   |N_{K_b}^X ∩ N_{K_b}^Y| = #{j: max(b_X(j), b_Y(j)) <= b}
   is obtained by histogram + cumulative sum. Cost O(N (D + log B)) per row,
   and the value is EXACT at the grid K (no within-row approximation).

Total cost O(M N (D + log B)) instead of O(N^2 (D + log N)).
Exact distance ties (zero probability for continuous data) may make the result
differ slightly from the exact version.
"""
import numpy as np


def default_K_grid(N, n_K=100):
    """Roughly log-spaced grid of K values on [1, N-2].

    Parameters
    ----------
    N : int
        Number of points.
    n_K : int
        Target number of grid points (fewer after rounding and deduplication).

    Returns
    -------
    K : int64 array
        Sorted unique neighborhood sizes in [1, N-2].
    """
    K = np.unique(np.round(np.logspace(0, np.log10(N - 2), n_K)).astype(np.int64))
    return K[(K >= 1) & (K <= N - 2)]


def _auc_weights(Ks, N):
    """Weights w such that AUC = sum_b w_b R_NX(K_b), with R_NX linearly
    interpolated in K between grid points (constant outside the grid)."""
    Kall = np.arange(1, N - 1, dtype=float)
    inv = 1.0 / Kall
    B = len(Ks)
    w = np.zeros(B)
    w[0] += inv[Kall <= Ks[0]].sum()
    w[-1] += inv[Kall > Ks[-1]].sum()
    if B > 1:
        inside = (Kall > Ks[0]) & (Kall <= Ks[-1])
        Kin = Kall[inside]
        seg = np.searchsorted(Ks, Kin, side="left") - 1  # Ks[seg] < K <= Ks[seg+1]
        lam = (Kin - Ks[seg]) / (Ks[seg + 1] - Ks[seg])
        w += np.bincount(seg, weights=(1 - lam) * inv[inside], minlength=B)
        w += np.bincount(seg + 1, weights=lam * inv[inside], minlength=B)
    return w / inv.sum()


def rnx_monte_carlo(X, Y, Ks=None, n_rows=1000, seed=None, rows=None,
                    max_batch_elems=2e7):
    """Estimate R_NX(K) at the grid values of K from M randomly drawn rows.

    Parameters
    ----------
    X, Y : (N, D) and (N, d) arrays
        Data and embedding (Euclidean distances).
    Ks : array of int, optional
        Grid of K (integers in [1, N-2]); default: default_K_grid(N).
    n_rows : int
        Number M of rows drawn (all rows if n_rows >= N).
    seed : int, optional
        Random generator seed.
    rows : array of int, optional
        Explicit row indices (overrides n_rows and seed).
    max_batch_elems : float
        Approximate maximum number of distance entries per batch.

    Returns
    -------
    dict with keys K, QNX, RNX, se_QNX, se_RNX, AUC, se_AUC, rows,
    and q (M x B, per-row contributions q_i(K)).
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    X = X[:, None] if X.ndim == 1 else X
    Y = Y[:, None] if Y.ndim == 1 else Y
    N = X.shape[0]
    if Y.shape[0] != N:
        raise ValueError("X and Y must have the same number of points")
    Ks = default_K_grid(N) if Ks is None else np.unique(np.asarray(Ks, dtype=np.int64))
    if Ks[0] < 1 or Ks[-1] > N - 2:
        raise ValueError("K values must be in [1, N-2]")
    if rows is None:
        rng = np.random.default_rng(seed)
        rows = np.arange(N) if n_rows >= N else rng.choice(N, n_rows, replace=False)
    rows = np.asarray(rows)
    M, B = len(rows), len(Ks)

    sX = np.einsum("ij,ij->i", X, X)
    sY = np.einsum("ij,ij->i", Y, Y)
    kth = Ks - 1  # point i is set to +inf, so rank K <-> index K-1
    overlap = np.empty((M, B))
    batch = int(max(1, min(512, max_batch_elems // N)))
    for s in range(0, M, batch):
        idx = rows[s:s + batch]
        a = np.arange(len(idx))
        dx = np.maximum(sX[idx, None] + sX[None, :] - 2.0 * X[idx] @ X.T, 0.0)
        dy = np.maximum(sY[idx, None] + sY[None, :] - 2.0 * Y[idx] @ Y.T, 0.0)
        dx[a, idx] = np.inf
        dy[a, idx] = np.inf
        tx = np.partition(dx, kth, axis=1)[:, kth]
        ty = np.partition(dy, kth, axis=1)[:, kth]
        for r in a:
            bx = np.searchsorted(tx[r], dx[r], side="left")  # smallest b: d <= t_b
            by = np.searchsorted(ty[r], dy[r], side="left")
            m = np.maximum(bx, by)                            # B = off grid
            overlap[s + r] = np.bincount(m, minlength=B + 1)[:B].cumsum()

    return summarize_overlap(overlap, Ks, N, rows)


def summarize_overlap(overlap, Ks, N, rows):
    """Estimates and standard errors from per-row overlaps.

    Parameters
    ----------
    overlap : (M, B) array
        overlap[a, b] = |N_{K_b}^X(rows[a]) ∩ N_{K_b}^Y(rows[a])|.
    Ks : (B,) array of int
        Grid of K.
    N : int
        Total number of points.
    rows : (M,) array of int
        Sampled row indices.

    Returns
    -------
    dict
        Same keys as rnx_monte_carlo.
    """
    Ks = np.asarray(Ks)
    M, B = overlap.shape
    q = overlap / Ks
    fpc = 1.0 - M / N  # finite population correction (sampling without replacement)
    QNX = q.mean(axis=0)
    scale = (N - 1) / (N - 1 - Ks)
    RNX = scale * QNX - Ks / (N - 1 - Ks)
    w = _auc_weights(Ks.astype(float), N)
    Ri = scale * q - Ks / (N - 1 - Ks)        # per-row R_NX
    auc_i = Ri @ w
    if M > 1:
        se_Q = np.sqrt(fpc * q.var(axis=0, ddof=1) / M)
        se_auc = np.sqrt(fpc * auc_i.var(ddof=1) / M)
    else:
        se_Q = np.full(B, np.nan)
        se_auc = np.nan
    return {"K": Ks, "QNX": QNX, "RNX": RNX, "se_QNX": se_Q,
            "se_RNX": scale * se_Q, "AUC": auc_i.mean(), "se_AUC": se_auc,
            "rows": rows, "q": q}


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    for N in [10_000, 100_000, 1_000_000]:
        X = rng.standard_normal((N, 10))
        Y = X[:, :2]
        t = time.perf_counter()
        r = rnx_monte_carlo(X, Y, n_rows=500, seed=1)
        print(f"N={N:>8d}  M=500  B={len(r['K'])}  "
              f"AUC={r['AUC']:.4f} ± {r['se_AUC']:.4f}  {time.perf_counter() - t:.1f} s")
