"""Barnes-Hut t-SNE (scikit-learn) on CoverType (UCI #31).

Usage: python examples/covertype/tsne.py N [N ...]   (N = 0 for the full dataset)
Writes tsne_N.npy (embedding) and idx_N.npy (point indices) to DATA
(default <repo>/data/covertype/, override with the COVERTYPE_DIR environment variable).

Preprocessing: the 10 quantitative variables are standardized, the 44 binary
indicators (wilderness areas, soil types) are kept as 0/1.
"""
import gzip
import io
import os
import sys
import time
import urllib.request
import zipfile
import numpy as np
from sklearn.manifold import TSNE

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(os.environ.get("COVERTYPE_DIR", os.path.join(_REPO, "data", "covertype")), "")
URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"


def ensure_data():
    """Make sure DATA/covtype.npy exists, downloading it from UCI if needed.

    Downloads covertype.zip, extracts covtype.data.gz, parses it (comma-separated
    integers, 54 features + class label) and saves it as a float32 (581012, 55)
    array.

    Returns
    -------
    path : str
        Path to covtype.npy.
    """
    path = DATA + "covtype.npy"
    if os.path.exists(path):
        return path
    os.makedirs(DATA, exist_ok=True)
    print(f"Downloading {URL} ...", flush=True)
    with urllib.request.urlopen(URL) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        gz = z.read("covtype.data.gz")
    with gzip.open(io.BytesIO(gz), "rt") as f:
        A = np.loadtxt(f, delimiter=",", dtype=np.int64)
    np.save(path, A.astype(np.float32))
    print(f"Wrote {path} {A.shape}", flush=True)
    return path


def load_covertype():
    """Load CoverType: standardized features X (N x 54) and class labels y."""
    A = np.load(ensure_data()).astype(np.float64)
    X, y = A[:, :54], A[:, 54].astype(int)
    q = X[:, :10]
    X[:, :10] = (q - q.mean(0)) / q.std(0)
    return X, y


def subsample(N_total, N, seed=0):
    if N == 0 or N >= N_total:
        return np.arange(N_total)
    return np.sort(np.random.default_rng(seed).choice(N_total, N, replace=False))


if __name__ == "__main__":
    X, y = load_covertype()
    for N in map(int, sys.argv[1:]):
        idx = subsample(len(X), N)
        t = time.perf_counter()
        Y = TSNE(n_components=2, perplexity=30, method="barnes_hut", angle=0.5,
                 init="pca", learning_rate="auto", max_iter=1000, n_jobs=-1,
                 random_state=0, verbose=1).fit_transform(X[idx])
        tag = len(idx)
        np.save(DATA + f"tsne_{tag}.npy", Y.astype(np.float64))
        np.save(DATA + f"idx_{tag}.npy", idx)
        print(f"BH t-SNE N={tag}: {time.perf_counter() - t:.0f} s", flush=True)
