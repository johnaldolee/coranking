# coranking

Rank-based quality assessment of dimensionality reduction, in **Python** and
**Matlab/Octave**:

- the **coranking matrix** Q and the criteria derived from it: Q_NX(K),
  R_NX(K), LCMC(K), B_NX(K) and the AUC of R_NX on a log scale
  (Lee & Verleysen, 2009);
- a **scalable estimator of R_NX(K)** for large N (10^5 to 10^6 points and
  more), with standard errors, on a grid of K values covering 1 to N-2;
- optional **C++ MEX** and **GPU** (Metal on Apple Silicon, CUDA) backends.

![R_NX(K) of Barnes-Hut t-SNE on CoverType](docs/covertype_rnx.png)

## Why a scalable estimator?

The exact coranking matrix needs all N^2 pairwise distances and a sort of every
row: O(N^2 log N) time. For N = 581,012 (CoverType) this is out of reach.
The estimator here relies on two ideas:

1. **Monte-Carlo over rows.** Q_NX(K) is an average over points i of
   q_i(K) = |N_K^X(i) ∩ N_K^Y(i)| / K. Averaging q_i(K) over M rows drawn
   uniformly without replacement gives an *unbiased* estimate of Q_NX(K),
   hence of R_NX(K), which is affine in Q_NX(K). Standard errors include the
   finite-population correction; the AUC gets its own standard error.
2. **Per-row binning on a grid of K.** For K_1 < ... < K_B, the thresholds
   t_b (K_b-th smallest distance of row i) are found by selection instead of
   sorting. Each point j falls into the first bin b with d_ij <= t_b, and
   |N_{K_b}^X ∩ N_{K_b}^Y| = #{j : max(b_X(j), b_Y(j)) <= b} follows from one
   histogram and a cumulative sum. Values are **exact** at the grid points;
   only the row sampling is random.

Total cost: O(M N (D + log B)) instead of O(N^2 (D + log N)).

## Installation

Python (only NumPy is required):

```bash
pip install git+https://github.com/johnaldolee/coranking.git
```

or, from a clone, `pip install -e ".[test]"`.

Matlab / Octave: add the `matlab/` folder to the path. The optional MEX
files are compiled with `build_mex` (see below); without them,
`rnx_monte_carlo` falls back to a pure Matlab implementation.

## Quick start

### Python

```python
import numpy as np
from coranking import coranking_matrix, quality_criteria, rnx_monte_carlo

X = np.random.randn(2000, 10)          # high-dimensional data
Y = X[:, :2]                           # an embedding

# exact (small N)
crit = quality_criteria(coranking_matrix(X, Y))
print(crit["AUC"], crit["RNX"][:10])

# scalable (large N): 1000 sampled rows, ~100 log-spaced K values
r = rnx_monte_carlo(X, Y, n_rows=1000, seed=0)
print(f"AUC = {r['AUC']:.4f} +/- {r['se_AUC']:.4f}")
# r["K"], r["RNX"], r["se_RNX"], r["QNX"], r["se_QNX"]

# GPU (needs the compiled library, see gpu/README.md)
from coranking.gpu import rnx_monte_carlo_gpu
r = rnx_monte_carlo_gpu(X, Y, n_rows=1000, seed=0)
```

### Matlab / Octave

```matlab
addpath('matlab')
X = randn(2000, 10); Y = X(:, 1:2);

c = coranking_quality(coranking_matrix(X, Y));   % exact: c.K, c.RNX, c.AUC, ...

r = rnx_monte_carlo(X, Y, [], 1000);             % scalable, backend 'auto'
fprintf('AUC = %.4f +/- %.4f\n', r.AUC, r.se_AUC);

r = rnx_monte_carlo(X, Y, [], 1000, [], 'gpu');  % 'sort', 'mex' or 'gpu'
```

## Backends and performance

| Backend | Python | Matlab / Octave | Per-row cost |
|---|---|---|---|
| sort | — | `'sort'` | O(N log N) |
| selection (CPU) | `np.partition` | `'mex'` (`overlap_mex`) | O(N log B) |
| GPU | `coranking.gpu` | `'gpu'` | radix select, 3 passes |

Full CoverType (N = 581,012, D = 54, 2-D t-SNE), M = 2000 rows, B = 92,
Apple M4 Max:

| Implementation | Time |
|---|---|
| Octave, `sort` | 172 s |
| Octave, `overlap_mex` | 11 s |
| Matlab R2025a, `sort` | 33 s |
| Matlab R2025a, `overlap_mex` | 8 s |
| Python, `np.partition` | 80 s |
| Metal GPU (Python, Matlab or Octave) | 0.6 s |

The CUDA backend shares its kernels with the Metal one but has **not yet been
tested on NVIDIA hardware**.

## Building the native code

CPU MEX files (Matlab or Octave), from the repository root:

```matlab
addpath('matlab'); build_mex          % build_mex(true) also builds the GPU MEX
```

GPU library: see [gpu/README.md](gpu/README.md) (one `clang++` command on macOS,
one `nvcc` command on Linux). The Python package finds it in the repository's
`gpu/` folder after an editable install (`pip install -e .`); otherwise set
`CORANKING_GPU_LIB` to the library's full path.

## Tests

```bash
pytest -q
```

```bash
octave --no-gui --eval "addpath('matlab/tests'); test_coranking; test_rnx_monte_carlo; test_backends"
```

Backends that are not compiled are skipped.

## Example: t-SNE on CoverType

`examples/covertype/` reproduces the figure above: download and prepare the
UCI CoverType data, run Barnes-Hut t-SNE (scikit-learn), and compare
Monte-Carlo and exact R_NX(K).

```bash
pip install -e ".[examples]"
python examples/covertype/tsne.py 20000 100000 0              # 0 = full data set (~10 min)
python examples/covertype/evaluate.py 20000 1 100,300,1000,3000 20
python examples/covertype/evaluate.py 100000 1 1000 5         # exact: O(N^2), long
python examples/covertype/evaluate.py 581012 0 2000 1
python examples/covertype/figure.py
```

`evaluate.py N exact M1,M2,... R` computes the exact R_NX(K) if `exact` is 1
and R Monte-Carlo estimates for each sample size M_i; `figure.py` needs the
three evaluations above.

Data go to `data/covertype/` (or `$COVERTYPE_DIR`), which is not tracked by git.
On the full data set, the estimate with M = 2000 rows is AUC = 0.411 ± 0.003
for t-SNE versus 0.153 for PCA.

## Repository layout

```
src/coranking/   Python package (matrix.py, scalable.py, gpu.py)
tests/           Python tests (pytest)
matlab/          Matlab/Octave functions, build_mex.m, tests/
mex/             C++ MEX sources (selection and binning)
gpu/             Metal and CUDA kernels, C API, GPU MEX, gpu/README.md
examples/        CoverType / t-SNE example
docs/            figures
```

## References

J. A. Lee and M. Verleysen, "Quality assessment of dimensionality reduction:
Rank-based criteria", *Neurocomputing* 72(7–9):1431–1443, 2009.

J. A. Lee, Diego H. Peluffo-Ordóñez, and M. Verleysen,  
"Multi-scale similarities in stochastic neighbour embedding: 
Reducing dimensionality while preserving both local and global structure",
*Neurocomputing* 169(5):246-261, 2015.

## License

MIT, see [LICENSE](LICENSE).
