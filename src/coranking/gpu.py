"""Monte-Carlo R_NX(K) on the GPU (Metal on Apple Silicon, CUDA elsewhere).

Loads librnx_metal.dylib, librnx_cuda.so or rnx_cuda.dll (same C API, see
gpu/rnx_gpu.h) and returns the same dict as coranking.scalable.rnx_monte_carlo.
Distances are computed in float32 on the GPU.

The library is looked up, in order, at:
  1. the full path given by the environment variable CORANKING_GPU_LIB;
  2. the package directory (next to this module);
  3. <repo>/gpu/, where it is built (see gpu/README.md).
"""
import ctypes
import os
import sys
import numpy as np

from .scalable import default_K_grid, summarize_overlap

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_GPU_DIR = os.path.join(os.path.dirname(os.path.dirname(_PKG_DIR)), "gpu")
_lib = None


def _load():
    global _lib
    if _lib is not None:
        return _lib
    names = {"darwin": ["librnx_metal.dylib"], "win32": ["rnx_cuda.dll"]}.get(
        sys.platform, ["librnx_cuda.so"])
    candidates = []
    env = os.environ.get("CORANKING_GPU_LIB")
    if env:
        candidates.append(env)
    dirs = [_PKG_DIR, _REPO_GPU_DIR]
    candidates += [os.path.join(d, n) for d in dirs for n in names]
    for p in candidates:
        if os.path.exists(p):
            lib = ctypes.CDLL(p)
            i64p = np.ctypeslib.ndpointer(np.int64, flags="C_CONTIGUOUS")
            f32p = np.ctypeslib.ndpointer(np.float32, flags="C_CONTIGUOUS")
            lib.rnx_gpu_overlap.argtypes = [
                f32p, f32p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
                i64p, ctypes.c_int64, i64p, ctypes.c_int32,
                np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS"),
                ctypes.c_char_p, ctypes.c_int32]
            lib.rnx_gpu_overlap.restype = ctypes.c_int
            lib.rnx_gpu_device_name.restype = ctypes.c_char_p
            _lib = lib
            return lib
    searched = ([f"CORANKING_GPU_LIB={env}"] if env else []) + dirs
    raise OSError(f"GPU library ({', '.join(names)}) not found; searched: "
                  f"{', '.join(searched)} (see gpu/README.md to build it)")


def device_name():
    """Return the name of the GPU device used by the native library."""
    return _load().rnx_gpu_device_name().decode()


def gpu_overlap(X, Y, rows, Ks):
    """Overlaps |N_K^X(i) ∩ N_K^Y(i)| computed on the GPU.

    Parameters
    ----------
    X, Y : (N, D) and (N, d) arrays
        Data and embedding (converted to float32).
    rows : (M,) array of int
        Row indices i.
    Ks : (B,) array of int
        Grid of K.

    Returns
    -------
    overlap : (M, B) float64 array
    """
    lib = _load()
    X = np.ascontiguousarray(X, dtype=np.float32)
    Y = np.ascontiguousarray(Y, dtype=np.float32)
    X = X[:, None] if X.ndim == 1 else X
    Y = Y[:, None] if Y.ndim == 1 else Y
    rows = np.ascontiguousarray(rows, dtype=np.int64)
    Ks = np.ascontiguousarray(Ks, dtype=np.int64)
    out = np.empty((len(rows), len(Ks)))
    err = ctypes.create_string_buffer(512)
    rc = lib.rnx_gpu_overlap(X, Y, X.shape[0], X.shape[1], Y.shape[1], rows, len(rows),
                             Ks, len(Ks), out, err, len(err))
    if rc:
        raise RuntimeError(f"rnx_gpu_overlap ({rc}): {err.value.decode()}")
    return out


def rnx_monte_carlo_gpu(X, Y, Ks=None, n_rows=1000, seed=None, rows=None):
    """Same as coranking.scalable.rnx_monte_carlo, but on the GPU.

    Parameters and returned dict are those of rnx_monte_carlo (without
    max_batch_elems).
    """
    N = len(X)
    Ks = default_K_grid(N) if Ks is None else np.unique(np.asarray(Ks, dtype=np.int64))
    if rows is None:
        rng = np.random.default_rng(seed)
        rows = np.arange(N) if n_rows >= N else rng.choice(N, n_rows, replace=False)
    rows = np.asarray(rows)
    return summarize_overlap(gpu_overlap(X, Y, rows, Ks), Ks, N, rows)
