import numpy as np
import pytest

from coranking.matrix import coranking_matrix, quality_criteria
from coranking.scalable import rnx_monte_carlo, default_K_grid, _auc_weights


@pytest.fixture(scope="module")
def setup():
    rng = np.random.default_rng(0)
    N = 300
    X = rng.standard_normal((N, 6))
    Y = np.tanh(X[:, :2]) + 0.05 * rng.standard_normal((N, 2))
    exact = quality_criteria(coranking_matrix(X, Y))
    return X, Y, exact


def test_grid():
    K = default_K_grid(10_000)
    assert K[0] == 1 and K[-1] == 9998 and np.all(np.diff(K) > 0)


def test_all_rows_is_exact(setup):
    """Without subsampling, binning gives the exact R_NX at the grid K."""
    X, Y, exact = setup
    N = len(X)
    r = rnx_monte_carlo(X, Y, n_rows=N)
    np.testing.assert_allclose(r["RNX"], exact["RNX"][r["K"] - 1], atol=1e-12)
    np.testing.assert_allclose(r["se_RNX"], 0.0, atol=1e-12)  # fpc = 0


def test_all_K_grid_gives_exact_auc(setup):
    X, Y, exact = setup
    N = len(X)
    r = rnx_monte_carlo(X, Y, Ks=np.arange(1, N - 1), n_rows=N)
    assert r["AUC"] == pytest.approx(exact["AUC"], abs=1e-12)


def test_log_grid_auc_is_close(setup):
    X, Y, exact = setup
    # interpolation error only; decreases with grid density
    r = rnx_monte_carlo(X, Y, Ks=default_K_grid(len(X), 30), n_rows=len(X))
    assert r["AUC"] == pytest.approx(exact["AUC"], abs=5e-3)
    r = rnx_monte_carlo(X, Y, Ks=default_K_grid(len(X), 100), n_rows=len(X))
    assert r["AUC"] == pytest.approx(exact["AUC"], abs=1e-3)


def test_auc_weights_sum_to_one():
    w = _auc_weights(np.array([3.0, 10.0, 50.0, 90.0]), 100)
    assert w.sum() == pytest.approx(1.0)


def test_unbiased_and_se_calibrated(setup):
    """Mean of estimates ≈ exact; spread ≈ reported standard error."""
    X, Y, exact = setup
    Ks = np.array([1, 5, 20, 80, 200])
    est, se = [], []
    for s in range(400):
        r = rnx_monte_carlo(X, Y, Ks=Ks, n_rows=30, seed=s)
        est.append(r["RNX"]); se.append(r["se_RNX"])
    est, se = np.array(est), np.array(se)
    truth = exact["RNX"][Ks - 1]
    z = (est.mean(0) - truth) / (est.std(0, ddof=1) / np.sqrt(len(est)))
    assert np.all(np.abs(z) < 4), z
    # se^2 is unbiased for the variance (se is not): compare with the root mean square
    ratio = est.std(0, ddof=1) / np.sqrt((se ** 2).mean(0))
    assert np.all((ratio > 0.8) & (ratio < 1.25)), ratio


def test_imposed_rows_match_full_subset(setup):
    X, Y, exact = setup
    rows = np.arange(0, len(X), 7)
    r1 = rnx_monte_carlo(X, Y, rows=rows)
    r2 = rnx_monte_carlo(X, Y, rows=rows, max_batch_elems=1)  # batch = 1 row
    np.testing.assert_allclose(r1["q"], r2["q"])
