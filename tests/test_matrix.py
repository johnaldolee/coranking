import numpy as np
import pytest
from sklearn.manifold import trustworthiness

from coranking.matrix import (coranking_matrix, coranking_matrix_from_distances,
                       quality_criteria, rank_matrix, _sqdist)


def naive_coranking(X, Y):
    """Direct (loop-based) implementation for validation."""
    N = len(X)
    DX, DY = _sqdist(X), _sqdist(Y)
    Q = np.zeros((N - 1, N - 1), dtype=int)
    for i in range(N):
        ox = [j for j in np.argsort(DX[i], kind="stable") if j != i]
        oy = [j for j in np.argsort(DY[i], kind="stable") if j != i]
        rx = {j: k + 1 for k, j in enumerate(ox)}
        ry = {j: k + 1 for k, j in enumerate(oy)}
        for j in range(N):
            if j != i:
                Q[rx[j] - 1, ry[j] - 1] += 1
    return Q


@pytest.fixture
def data():
    rng = np.random.default_rng(42)
    X = rng.standard_normal((80, 5))
    Y = X[:, :2] + 0.1 * rng.standard_normal((80, 2))
    return X, Y


def test_matches_naive(data):
    X, Y = data
    np.testing.assert_array_equal(coranking_matrix(X, Y), naive_coranking(X, Y))


def test_marginals(data):
    X, Y = data
    N = len(X)
    Q = coranking_matrix(X, Y)
    assert Q.shape == (N - 1, N - 1)
    # each point has exactly one neighbor at each rank
    np.testing.assert_array_equal(Q.sum(axis=0), N)
    np.testing.assert_array_equal(Q.sum(axis=1), N)
    assert Q.sum() == N * (N - 1)


def test_rank_matrix_is_permutation():
    rng = np.random.default_rng(1)
    R = rank_matrix(_sqdist(rng.standard_normal((30, 3))))
    assert np.all(np.diag(R) == 0)
    assert np.all(np.sort(R, axis=1) == np.arange(30))


def test_identity_embedding_is_perfect():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((50, 4))
    Y = 3.0 * X @ np.linalg.qr(rng.standard_normal((4, 4)))[0] + 7.0  # isometry + scaling
    Q = coranking_matrix(X, Y)
    np.testing.assert_array_equal(Q, np.diag(np.diag(Q)))
    c = quality_criteria(Q)
    np.testing.assert_allclose(c["QNX"], 1.0)
    np.testing.assert_allclose(c["RNX"], 1.0)
    np.testing.assert_allclose(c["BNX"], 0.0)
    assert c["AUC"] == pytest.approx(1.0)


def test_random_embedding_is_near_zero():
    rng = np.random.default_rng(3)
    X = rng.standard_normal((400, 5))
    Y = rng.standard_normal((400, 2))
    c = quality_criteria(coranking_matrix(X, Y))
    assert abs(c["AUC"]) < 0.02
    assert np.all(np.abs(c["RNX"][5:]) < 0.05)


def test_criteria_against_brute_force(data):
    X, Y = data
    N = len(X)
    Q = coranking_matrix(X, Y)
    c = quality_criteria(Q)
    RX, RY = rank_matrix(_sqdist(X)), rank_matrix(_sqdist(Y))
    for K in [1, 5, 20, N - 2]:
        nX = (RX >= 1) & (RX <= K)
        nY = (RY >= 1) & (RY <= K)
        overlap = np.sum(nX & nY) / (K * N)
        assert c["QNX"][K - 1] == pytest.approx(overlap)


def test_trustworthiness_matches_sklearn(data):
    """T(K) follows from Q: intrusions weighted by (k - K)."""
    X, Y = data
    N = len(X)
    Q = coranking_matrix(X, Y)
    for K in [3, 10]:
        k = np.arange(1, N)[:, None]  # high-dimensional ranks (rows)
        pen = np.sum(Q[K:, :K] * (k[K:] - K))
        T = 1 - 2.0 / (N * K * (2 * N - 3 * K - 1)) * pen
        assert T == pytest.approx(trustworthiness(X, Y, n_neighbors=K))


def test_precomputed_equals_data(data):
    X, Y = data
    np.testing.assert_array_equal(
        coranking_matrix_from_distances(np.sqrt(_sqdist(X)), _sqdist(Y)),
        coranking_matrix(X, Y))
