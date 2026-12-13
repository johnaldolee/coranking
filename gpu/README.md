# Monte-Carlo R_NX(K): MEX and GPU

## Files

| File | Role |
|---|---|
| `../mex/partition_mex.cpp` | CPU MEX: `T = partition_mex(D, K)`, equivalent of `np.partition(D, K-1, axis=0)[K-1]` (`std::nth_element` multiselection, O(N log B), columns in parallel) |
| `../mex/overlap_mex.cpp` | CPU MEX: `O = overlap_mex(DX, DY, K)`, per-column overlaps (thresholds + bins + histogram in C++) |
| `rnx_gpu.h` | Shared C API: `rnx_gpu_overlap(...)` |
| `rnx_metal.mm` | Metal backend (Apple Silicon), kernels compiled at run time |
| `rnx_cuda.cu` | CUDA backend, same kernels (**untested on NVIDIA GPUs**) |
| `rnx_overlap_gpu_mex.cpp` | Matlab/Octave MEX → `rnx_gpu_overlap` (Metal or CUDA) |
| `../src/coranking/gpu.py` | Python wrapper (ctypes): `rnx_monte_carlo_gpu(...)` |
| `../matlab/rnx_monte_carlo.m` | Matlab/Octave entry point (backends `'sort'`, `'mex'`, `'gpu'`) |

## GPU algorithm (per row i, B thresholds)

1. float32 distances (direct differences, `fma`) → uint32 keys (bit pattern of a float ≥ 0).
2. Multiple radix selection: 3 histogram passes (11, 11, 10 bits) yield the B exact thresholds.
3. Bin of each j by binary search, histogram of max(b_X, b_Y), cumulative sum.

O(N (D + d + log B)) per row, no sorting. The result is bit-for-bit identical to a
float32 CPU reference (`../tests/test_gpu.py`; Matlab/Octave: `../matlab/tests/test_backends.m`).

## Building

macOS (Apple Silicon), from this directory:

```bash
clang++ -O2 -std=c++17 -fobjc-arc -mmacosx-version-min=13.0 -shared -install_name @rpath/librnx_metal.dylib -o librnx_metal.dylib rnx_metal.mm -framework Metal -framework Foundation
```
```bash
mkoctfile --mex rnx_overlap_gpu_mex.cpp -L. -lrnx_metal -Wl,-rpath,@loader_path
```
Matlab (tested with R2025a, Xcode / macOS SDK 27.2):
`mex rnx_overlap_gpu_mex.cpp -L. -lrnx_metal LINKEXPORTCPP='' LDFLAGS='$LDFLAGS -Wl,-rpath,@loader_path'`

`LINKEXPORTCPP=''` is required with recent Xcode versions: for a `.cpp` file, `mex`
exports the MEX C++ API symbols by default (`cppMexFunction.map`), which the
recent linker rejects when they are missing (our MEX files use the C API).

Linux (CUDA):

```bash
nvcc -O3 -Xcompiler -fPIC -shared -o librnx_cuda.so rnx_cuda.cu
```
Matlab: `mex rnx_overlap_gpu_mex.cpp -L. -lrnx_cuda LDFLAGS='$LDFLAGS -Wl,-rpath,$ORIGIN'`

CPU MEX files, from `../mex` (`partition_mex.cpp` and `overlap_mex.cpp`, which share `multiselect.hpp`):
`mex -O overlap_mex.cpp LINKEXPORTCPP=''` (Matlab) or `mkoctfile --mex -O2 overlap_mex.cpp` (Octave), same for `partition_mex.cpp`.
The `'mex'` backend of `rnx_monte_carlo.m` uses `overlap_mex` if it is compiled, otherwise `partition_mex` + `histc`.

## Usage

Matlab/Octave (with `../matlab` on the path): `rnx_monte_carlo(X, Y, Ks, nRows, rows, backend)` with
`backend` = `'auto'` (mex if compiled, otherwise sort), `'sort'`, `'mex'` or `'gpu'`.

Python: `from coranking.gpu import rnx_monte_carlo_gpu`.
The wrapper looks for the library in this directory (or next to the module); it also honors the
environment variable `CORANKING_GPU_LIB` (full path to the library).

## Benchmarks (full CoverType, N = 581,012, D = 54, 2D t-SNE, M = 2000, B = 92, Apple M4 Max)

| Implementation | Time |
|---|---|
| Octave, `sort` | 172 s |
| Octave, `partition_mex` + `histc` | 50 s |
| Octave, `overlap_mex` | 11 s |
| Matlab R2025a, `sort` | 33 s |
| Matlab R2025a, `partition_mex` + `histc` | 33 s |
| Matlab R2025a, `overlap_mex` | 8 s |
| Python, `np.partition` | 80 s |
| Python, Octave or Matlab, Metal | 0.6 s |

`overlap_mex` does thresholds, bins and histogram in C++; with `partition_mex`
alone, the `histc` binning in Matlab ate up the gain from the selection.
