/* rnx_gpu.h -- C API shared by the GPU backends (Metal: rnx_metal.mm, CUDA: rnx_cuda.cu).
 *
 * For each row i = rows[a] (0-based), computes the exact overlap
 *   overlap[a*B + b] = |N_{K_b}^X(i) intersect N_{K_b}^Y(i)|,  b = 0..B-1,
 * where N_K(i) = the K nearest neighbors of i (Euclidean distance, i excluded).
 *
 * Per-row algorithm (entirely on the GPU):
 *   1. float32 distances d_ij (direct differences) -> uint32 keys (bit pattern
 *      of a float >= 0, which increases like an integer); i -> +inf;
 *   2. multiple radix selection: 3 histogram passes (11, 11, 10 bits)
 *      determine exactly the B thresholds t_b (K_b-th smallest key);
 *   3. b_X(j) = smallest b such that key_j <= t_b (binary search), same for Y;
 *      histogram of max(b_X, b_Y), then cumulative sum.
 *   Cost O(N (D + d + log B)) per row, no sorting.
 *
 * X: N x D, Y: N x d, float32, row-major (C order; from Matlab, pass X').
 * Ks: strictly increasing ranks in [1, N-2].
 * Returns 0 on success, otherwise an error code, with a message in err.
 */
#ifndef RNX_GPU_H
#define RNX_GPU_H
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#if defined(_WIN32)
#define RNX_API __declspec(dllexport)
#else
#define RNX_API __attribute__((visibility("default")))
#endif

RNX_API int rnx_gpu_overlap(const float* X, const float* Y, int64_t N, int32_t D, int32_t d,
                            const int64_t* rows, int64_t M, const int64_t* Ks, int32_t B,
                            double* overlap, char* err, int32_t errlen);

/* Backend and device name, for information. */
RNX_API const char* rnx_gpu_device_name(void);

#ifdef __cplusplus
}
#endif
#endif
