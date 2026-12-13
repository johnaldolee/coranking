"""Evaluation of R_NX(K) (Monte-Carlo vs exact) for BH t-SNE on CoverType.

Usage: python examples/covertype/evaluate.py N exact(0/1) M1,M2,... R
  N      : embedding size (files tsne_N.npy / idx_N.npy, produced by tsne.py)
  exact  : 1 = exact computation over all rows (O(N^2)), 0 = no
  M_i    : Monte-Carlo sample sizes; R: repetitions per M
Writes eval_N.npz to DATA (default <repo>/data/covertype/, see tsne.py).
"""
import os
import sys
import time
import numpy as np
from sklearn.decomposition import PCA

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tsne import load_covertype, DATA  # noqa: E402
from coranking.scalable import rnx_monte_carlo, default_K_grid

N = int(sys.argv[1])
do_exact = sys.argv[2] == "1"
Ms = [int(m) for m in sys.argv[3].split(",")]
R = int(sys.argv[4])

X, y = load_covertype()
idx = np.load(DATA + f"idx_{N}.npy")
X = X[idx]
Y = np.load(DATA + f"tsne_{N}.npy")
Ypca = PCA(2, random_state=0).fit_transform(X)
Ks = default_K_grid(N)
out = {"K": Ks, "N": N}


def run(name, Z, **kw):
    t = time.perf_counter()
    r = rnx_monte_carlo(X, Z, Ks=Ks, **kw)
    return r, time.perf_counter() - t


def exact_parallel(Z, n_jobs=14):
    """All rows, split into chunks processed in parallel."""
    from joblib import Parallel, delayed
    from coranking.scalable import _auc_weights
    chunks = np.array_split(np.arange(N), 4 * n_jobs)
    qs = Parallel(n_jobs=n_jobs)(
        delayed(lambda c: rnx_monte_carlo(X, Z, Ks=Ks, rows=c)["q"])(c) for c in chunks)
    q = np.vstack(qs)
    scale, off = (N - 1) / (N - 1 - Ks), Ks / (N - 1 - Ks)
    Ri = scale * q - off
    return {"RNX": Ri.mean(0), "AUC": (Ri @ _auc_weights(Ks.astype(float), N)).mean()}


if do_exact:
    t = time.perf_counter()
    ex = exact_parallel(Y)
    dt = time.perf_counter() - t
    out.update(RNX_exact=ex["RNX"], AUC_exact=ex["AUC"])
    print(f"N={N} exact (all rows): AUC={ex['AUC']:.4f}  [{dt:.0f} s]", flush=True)
    expca = exact_parallel(Ypca)
    out.update(RNX_pca_exact=expca["RNX"], AUC_pca_exact=expca["AUC"])
    print(f"N={N} PCA exact: AUC={expca['AUC']:.4f}", flush=True)

for M in Ms:
    est, se, auc, se_auc, times = [], [], [], [], []
    for rep in range(R):
        r, dt = run("mc", Y, n_rows=M, seed=1000 * M + rep)
        est.append(r["RNX"]); se.append(r["se_RNX"])
        auc.append(r["AUC"]); se_auc.append(r["se_AUC"]); times.append(dt)
    est, se, auc, se_auc = map(np.array, (est, se, auc, se_auc))
    out[f"RNX_M{M}"], out[f"se_M{M}"] = est, se
    out[f"AUC_M{M}"], out[f"seAUC_M{M}"] = auc, se_auc
    msg = (f"N={N} M={M:5d} R={R}: AUC={auc.mean():.4f} (spread {auc.std(ddof=1):.4f},"
           f" reported se {np.sqrt((se_auc**2).mean()):.4f})  {np.mean(times):.1f} s/estimate")
    if do_exact:
        err = est - out["RNX_exact"]
        cover = np.mean(np.abs(err) <= 1.96 * se)
        cover_auc = np.mean(np.abs(auc - out["AUC_exact"]) <= 1.96 * se_auc)
        msg += (f"\n      max|err R_NX|={np.abs(err).max():.4f}  "
                f"mean AUC err={np.abs(auc - out['AUC_exact']).mean():.4f}  "
                f"95% CI coverage R_NX={cover:.3f}, AUC={cover_auc:.2f}")
    print(msg, flush=True)

r, _ = run("mc", Ypca, n_rows=max(Ms), seed=7)
out.update(RNX_pca_mc=r["RNX"], AUC_pca_mc=r["AUC"], seAUC_pca_mc=r["se_AUC"])
print(f"N={N} PCA Monte-Carlo M={max(Ms)}: AUC={r['AUC']:.4f} ± {r['se_AUC']:.4f}", flush=True)
np.savez(DATA + f"eval_{N}.npz", **out)
