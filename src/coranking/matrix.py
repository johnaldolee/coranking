"""Coranking matrix and associated quality criteria.

Reference: J. A. Lee, M. Verleysen, "Quality assessment of dimensionality
reduction: Rank-based criteria", Neurocomputing 72(7-9), 2009.

Conventions
-----------
- rho_ij: rank of j among the neighbors of i in the high-dimensional space (1..N-1)
- r_ij:   rank of j among the neighbors of i in the low-dimensional space (1..N-1)
- Q[k-1, l-1] = |{(i, j): rho_ij = k and r_ij = l}|   (Q is (N-1) x (N-1))
  rows = high-dimensional ranks, columns = low-dimensional ranks.
- Ties are broken by index (stable sort); point i itself always gets
  rank 0 and is excluded.
"""
import numpy as np


def _sqdist(X):
    X = np.asarray(X, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    s = np.sum(X * X, axis=1)
    D = s[:, None] + s[None, :] - 2.0 * X @ X.T
    np.maximum(D, 0.0, out=D)
    return D


def rank_matrix(D):
    """Rank matrix of a distance matrix.

    Parameters
    ----------
    D : (N, N) array
        Pairwise distances.

    Returns
    -------
    R : (N, N) int64 array
        R[i, j] = rank of j among the neighbors of i (R[i, i] = 0).
    """
    D = np.array(D, dtype=float, copy=True)
    N = D.shape[0]
    np.fill_diagonal(D, -np.inf)  # force the point itself to come first
    order = np.argsort(D, axis=1, kind="stable")
    R = np.empty((N, N), dtype=np.int64)
    rows = np.arange(N)[:, None]
    R[rows, order] = np.arange(N)[None, :]
    return R


def coranking_matrix_from_distances(DX, DY):
    """Coranking matrix from two N x N distance matrices.

    Parameters
    ----------
    DX, DY : (N, N) arrays
        Distances in the high- and low-dimensional spaces.

    Returns
    -------
    Q : (N-1, N-1) int array
        Coranking matrix (rows = high-dimensional ranks).
    """
    N = DX.shape[0]
    if DX.shape != (N, N) or DY.shape != (N, N):
        raise ValueError("DX and DY must both be N x N matrices")
    RX = rank_matrix(DX)
    RY = rank_matrix(DY)
    mask = ~np.eye(N, dtype=bool)
    idx = (RX[mask] - 1) * (N - 1) + (RY[mask] - 1)
    Q = np.bincount(idx, minlength=(N - 1) ** 2).reshape(N - 1, N - 1)
    return Q


def coranking_matrix(X, Y):
    """Coranking matrix between data X and embedding Y (Euclidean distances).

    Parameters
    ----------
    X : (N, D) array
        High-dimensional data.
    Y : (N, d) array
        Low-dimensional embedding.

    Returns
    -------
    Q : (N-1, N-1) int array
        Coranking matrix.
    """
    if len(X) != len(Y):
        raise ValueError("X and Y must have the same number of points")
    return coranking_matrix_from_distances(_sqdist(X), _sqdist(Y))


def quality_criteria(Q):
    """Quality criteria derived from the coranking matrix, for K = 1..N-2.

    Parameters
    ----------
    Q : (N-1, N-1) array
        Coranking matrix.

    Returns
    -------
    dict with keys
      K    : neighborhood sizes 1..N-2
      QNX  : Q_NX(K) = (1/KN) sum_{k,l<=K} Q_kl  (average overlap of K-neighborhoods)
      RNX  : R_NX(K) = ((N-1) Q_NX(K) - K) / (N-1-K)   (0 = random, 1 = perfect)
      LCMC : Q_NX(K) - K/(N-1)
      BNX  : (intrusions - extrusions)/(KN) in the K x K block
             (intrusion: low-dim. rank < high-dim. rank, i.e. l < k)
      AUC  : area under R_NX(K) on a log scale: sum R_NX(K)/K / sum 1/K
    """
    Q = np.asarray(Q, dtype=float)
    N = Q.shape[0] + 1
    K = np.arange(1, N - 1)
    # 2D cumulative sums: S[K-1] = sum of the K x K block
    C = Q.cumsum(axis=0).cumsum(axis=1)
    S = C[K - 1, K - 1]
    QNX = S / (K * N)
    RNX = ((N - 1) * QNX - K) / (N - 1 - K)
    LCMC = QNX - K / (N - 1)
    L = np.tril(Q, -1).cumsum(axis=0).cumsum(axis=1)[K - 1, K - 1]  # l < k
    U = np.triu(Q, 1).cumsum(axis=0).cumsum(axis=1)[K - 1, K - 1]   # l > k
    BNX = (L - U) / (K * N)
    AUC = np.sum(RNX / K) / np.sum(1.0 / K)
    return {"K": K, "QNX": QNX, "RNX": RNX, "LCMC": LCMC, "BNX": BNX, "AUC": AUC}


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.standard_normal((300, 10))
    Y = X[:, :2]
    crit = quality_criteria(coranking_matrix(X, Y))
    print("AUC(R_NX), projection onto 2 coordinates:", round(crit["AUC"], 4))
