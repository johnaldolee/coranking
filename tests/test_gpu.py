"""Tests for the GPU backend (Metal or CUDA). Skipped if the library is missing."""
import numpy as np
import pytest

try:
    from coranking.gpu import gpu_overlap, rnx_monte_carlo_gpu, device_name
    device_name()
except OSError as e:  # library not built
    pytest.skip(str(e), allow_module_level=True)

from coranking.scalable import rnx_monte_carlo, default_K_grid


def ref_overlap_f32(X, Y, rows, Ks):
    """CPU reference that exactly reproduces the GPU: float32 distances from
    direct differences accumulated with fma, then selection and binning."""
    N = len(X)
    out = np.empty((len(rows), len(Ks)))
    for a, i in enumerate(rows):
        bins = []
        for Z in (X, Y):
            s = np.zeros(N, np.float32)
            for k in range(Z.shape[1]):
                t = (Z[:, k] - Z[i, k]).astype(np.float32)
                # fma(t, t, s): exact product in float64, single rounding
                s = (s.astype(np.float64) + t.astype(np.float64) ** 2).astype(np.float32)
            s[i] = np.inf
            th = np.partition(s, Ks - 1)[Ks - 1]
            bins.append(np.searchsorted(th, s, side="left"))
        m = np.maximum(*bins)
        out[a] = np.bincount(m, minlength=len(Ks) + 1)[:len(Ks)].cumsum()
    return out


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((2000, 6)).astype(np.float32)
    Y = np.tanh(X[:, :2])
    return X, Y


def test_bit_exact_vs_reference(data):
    X, Y = data
    N = len(X)
    rows = np.arange(0, N, 5)
    for Ks in (np.arange(1, N - 1), default_K_grid(N), np.array([N - 2]), np.array([1])):
        np.testing.assert_array_equal(gpu_overlap(X, Y, rows, Ks), ref_overlap_f32(X, Y, rows, Ks))


def test_ties_integer_grid():
    """Many equal distances: the radix selection must remain exact."""
    rng = np.random.default_rng(1)
    X = rng.integers(0, 4, (1500, 3)).astype(np.float32)
    Y = rng.integers(0, 3, (1500, 2)).astype(np.float32)
    rows = rng.choice(1500, 200, replace=False)
    Ks = default_K_grid(1500, 40)
    np.testing.assert_array_equal(gpu_overlap(X, Y, rows, Ks), ref_overlap_f32(X, Y, rows, Ks))


def test_close_to_float64_cpu(data):
    X, Y = data
    N = len(X)
    rows = np.arange(N)
    g = rnx_monte_carlo_gpu(X, Y, rows=rows)
    c = rnx_monte_carlo(X.astype(np.float64), Y.astype(np.float64), rows=rows)
    np.testing.assert_allclose(g["RNX"], c["RNX"], atol=2e-3)
    assert g["AUC"] == pytest.approx(c["AUC"], abs=5e-4)


def test_multiple_batches_and_order(data):
    """Rows in arbitrary order, with repeats: results are per row."""
    X, Y = data
    rows = np.array([5, 1999, 0, 5, 1234])
    Ks = default_K_grid(len(X))
    o = gpu_overlap(X, Y, rows, Ks)
    np.testing.assert_array_equal(o[0], o[3])
    np.testing.assert_array_equal(o, ref_overlap_f32(X, Y, rows, Ks))


def test_bad_arguments(data):
    X, Y = data
    with pytest.raises(RuntimeError):
        gpu_overlap(X, Y, np.array([0]), np.array([0]))          # K = 0
    with pytest.raises(RuntimeError):
        gpu_overlap(X, Y, np.array([len(X)]), np.array([1]))     # row out of bounds
