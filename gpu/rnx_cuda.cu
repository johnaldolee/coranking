// rnx_cuda.cu -- CUDA backend of rnx_gpu_overlap (see rnx_gpu.h).
// Same algorithm and same kernels as rnx_metal.mm (multiple radix selection).
//
// UNTESTED on NVIDIA GPUs (written and syntax-checked on a machine without
// CUDA). To validate: python -m pytest tests/test_gpu.py
//
// Build:
//   Linux  : nvcc -O3 -Xcompiler -fPIC -shared -o librnx_cuda.so rnx_cuda.cu
//   Windows: nvcc -O3 -shared -o rnx_cuda.dll rnx_cuda.cu
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include "rnx_gpu.h"

#define NDIG 2048u
#define TG 256u
#define CH 4096u

__global__ void dist_keys(const float* __restrict__ X, const unsigned* __restrict__ rowsG,
                          unsigned* __restrict__ keys, unsigned N, unsigned D)
{
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x, g = blockIdx.y;
    if (j >= N) return;
    unsigned i = rowsG[g];
    const float* xi = X + (size_t)i * D;
    const float* xj = X + (size_t)j * D;
    float s = 0.0f;
    for (unsigned k = 0; k < D; ++k) { float t = xj[k] - xi[k]; s = fmaf(t, t, s); }
    keys[(size_t)g * N + j] = (j == i) ? 0x7f800000u : __float_as_uint(s);
}

__global__ void hist_first(const unsigned* __restrict__ keys, unsigned* hist, unsigned N, unsigned B)
{
    __shared__ unsigned loc[NDIG];
    for (unsigned t = threadIdx.x; t < NDIG; t += TG) loc[t] = 0;
    __syncthreads();
    unsigned g = blockIdx.y, j0 = blockIdx.x * CH, j1 = min(N, j0 + CH);
    for (unsigned j = j0 + threadIdx.x; j < j1; j += TG)
        atomicAdd(&loc[keys[(size_t)g * N + j] >> 21], 1u);
    __syncthreads();
    unsigned* h = hist + (size_t)g * B * NDIG;
    for (unsigned t = threadIdx.x; t < NDIG; t += TG)
        if (loc[t]) atomicAdd(&h[t], loc[t]);
}

__device__ __forceinline__ unsigned lower_bound_u(const unsigned* a, unsigned B, unsigned v)
{
    unsigned lo = 0, hi = B;
    while (lo < hi) { unsigned mid = (lo + hi) >> 1; if (a[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
}

__global__ void hist_refine(const unsigned* __restrict__ keys, const unsigned* __restrict__ prefix,
                            unsigned* hist, unsigned N, unsigned B,
                            unsigned prevShift, unsigned shift, unsigned mask)
{
    unsigned j = blockIdx.x * blockDim.x + threadIdx.x, g = blockIdx.y;
    if (j >= N) return;
    unsigned key = keys[(size_t)g * N + j];
    unsigned pref = key >> prevShift;
    const unsigned* P = prefix + (size_t)g * B;
    unsigned lb = lower_bound_u(P, B, pref);
    if (lb < B && P[lb] == pref)
        atomicAdd(&hist[((size_t)g * B + lb) * NDIG + ((key >> shift) & mask)], 1u);
}

__global__ void scan_digits(const unsigned* __restrict__ prefIn, unsigned* __restrict__ prefOut,
                            unsigned* rank, const unsigned* __restrict__ hist,
                            unsigned B, unsigned nbits)
{
    unsigned b = blockIdx.x * blockDim.x + threadIdx.x, g = blockIdx.y;
    if (b >= B) return;
    size_t idx = (size_t)g * B + b;
    unsigned p = prefIn[idx], grp = b;
    while (grp > 0 && prefIn[(size_t)g * B + grp - 1] == p) --grp;
    const unsigned* h = hist + ((size_t)g * B + grp) * NDIG;
    unsigned r = rank[idx], cum = 0, dg = 0, nd = 1u << nbits;
    for (; dg < nd; ++dg) { unsigned c = h[dg]; if (cum + c > r) break; cum += c; }
    prefOut[idx] = (p << nbits) | dg;
    rank[idx] = r - cum;
}

__global__ void final_count(const unsigned* __restrict__ kx, const unsigned* __restrict__ ky,
                            const unsigned* __restrict__ tx, const unsigned* __restrict__ ty,
                            unsigned* cnt, unsigned N, unsigned B)
{
    extern __shared__ unsigned loc[];   // B+1 counters
    for (unsigned t = threadIdx.x; t <= B; t += TG) loc[t] = 0;
    __syncthreads();
    unsigned g = blockIdx.y, j0 = blockIdx.x * CH, j1 = min(N, j0 + CH);
    const unsigned* TX = tx + (size_t)g * B;
    const unsigned* TY = ty + (size_t)g * B;
    for (unsigned j = j0 + threadIdx.x; j < j1; j += TG) {
        unsigned bx = lower_bound_u(TX, B, kx[(size_t)g * N + j]);
        unsigned by = lower_bound_u(TY, B, ky[(size_t)g * N + j]);
        atomicAdd(&loc[max(bx, by)], 1u);
    }
    __syncthreads();
    for (unsigned t = threadIdx.x; t <= B; t += TG)
        if (loc[t]) atomicAdd(&cnt[(size_t)g * (B + 1) + t], loc[t]);
}

namespace {
void seterr(char* err, int32_t n, const std::string& s)
{
    if (err && n > 0) { std::strncpy(err, s.c_str(), n - 1); err[n - 1] = 0; }
}

struct DevBuf {   // freed automatically
    void* p = nullptr;
    ~DevBuf() { if (p) cudaFree(p); }
    template <class T> T* as() { return static_cast<T*>(p); }
};
}  // namespace

#define CK(call) do { cudaError_t e_ = (call); if (e_ != cudaSuccess) { \
    seterr(err, errlen, std::string(#call ": ") + cudaGetErrorString(e_)); return 4; } } while (0)

extern "C" const char* rnx_gpu_device_name(void)
{
    static std::string name;
    int dev = 0; cudaDeviceProp p;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess)
        name = "CUDA: unavailable";
    else
        name = std::string("CUDA: ") + p.name;
    return name.c_str();
}

extern "C" int rnx_gpu_overlap(const float* X, const float* Y, int64_t N, int32_t D, int32_t d,
                               const int64_t* rows, int64_t M, const int64_t* Ks, int32_t B,
                               double* overlap, char* err, int32_t errlen)
{
    if (N < 3 || B < 1 || B > 4095 || D < 1 || d < 1) { seterr(err, errlen, "invalid arguments"); return 2; }
    for (int32_t b = 0; b < B; ++b)
        if (Ks[b] < 1 || Ks[b] > N - 2 || (b && Ks[b] <= Ks[b - 1])) {
            seterr(err, errlen, "Ks must be strictly increasing in [1, N-2]"); return 2;
        }
    for (int64_t a = 0; a < M; ++a)
        if (rows[a] < 0 || rows[a] >= N) { seterr(err, errlen, "row index out of range"); return 2; }

    size_t freeB = 0, totB = 0;
    CK(cudaMemGetInfo(&freeB, &totB));
    size_t perRow = 8 * (size_t)N + 4 * (size_t)B * NDIG + 32 * (size_t)B;
    size_t budget = std::min<size_t>(freeB / 2, (size_t)1 << 30);
    int64_t G = std::max<int64_t>(1, std::min<int64_t>({M, (int64_t)(budget / perRow),
                                                        (int64_t)(((size_t)1 << 31) / N), 1024, 65535}));
    const unsigned n32 = (unsigned)N, B32 = (unsigned)B;

    DevBuf dX, dY, dRows, kX, kY, pXa, pXb, rX, pYa, pYb, rY, hist, cnt;
    CK(cudaMalloc(&dX.p, sizeof(float) * N * D));
    CK(cudaMalloc(&dY.p, sizeof(float) * N * d));
    CK(cudaMemcpy(dX.p, X, sizeof(float) * N * D, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dY.p, Y, sizeof(float) * N * d, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&dRows.p, 4 * G));
    CK(cudaMalloc(&kX.p, 4 * G * N)); CK(cudaMalloc(&kY.p, 4 * G * N));
    for (DevBuf* b : {&pXa, &pXb, &rX, &pYa, &pYb, &rY}) CK(cudaMalloc(&b->p, 4 * G * B));
    CK(cudaMalloc(&hist.p, 4 * (size_t)G * B * NDIG));
    CK(cudaMalloc(&cnt.p, 4 * G * (B + 1)));

    std::vector<unsigned> hRows(G), hRank((size_t)G * B), hCnt((size_t)G * (B + 1));
    for (int64_t t = 0; t < G; ++t)
        for (int32_t b = 0; b < B; ++b) hRank[t * B + b] = (unsigned)(Ks[b] - 1);

    for (int64_t a0 = 0; a0 < M; a0 += G) {
        const unsigned g = (unsigned)std::min<int64_t>(G, M - a0);
        for (unsigned t = 0; t < g; ++t) hRows[t] = (unsigned)rows[a0 + t];
        CK(cudaMemcpy(dRows.p, hRows.data(), 4 * g, cudaMemcpyHostToDevice));
        CK(cudaMemset(pXa.p, 0, 4 * g * B)); CK(cudaMemset(pYa.p, 0, 4 * g * B));
        CK(cudaMemcpy(rX.p, hRank.data(), 4 * g * B, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(rY.p, hRank.data(), 4 * g * B, cudaMemcpyHostToDevice));
        CK(cudaMemset(cnt.p, 0, 4 * g * (B + 1)));

        dim3 gridNG((n32 + TG - 1) / TG, g), chunks((n32 + CH - 1) / CH, g);
        dim3 gridB((B32 + 255) / 256, g);
        dist_keys<<<gridNG, TG>>>(dX.as<float>(), dRows.as<unsigned>(), kX.as<unsigned>(), n32, (unsigned)D);
        dist_keys<<<gridNG, TG>>>(dY.as<float>(), dRows.as<unsigned>(), kY.as<unsigned>(), n32, (unsigned)d);

        auto select = [&](unsigned* keys, unsigned* pa, unsigned* pb, unsigned* rank) -> cudaError_t {
            size_t hb = 4 * (size_t)g * B * NDIG;
            cudaMemset(hist.p, 0, hb);
            hist_first<<<chunks, TG>>>(keys, hist.as<unsigned>(), n32, B32);
            scan_digits<<<gridB, 256>>>(pa, pb, rank, hist.as<unsigned>(), B32, 11);
            cudaMemset(hist.p, 0, hb);
            hist_refine<<<gridNG, TG>>>(keys, pb, hist.as<unsigned>(), n32, B32, 21, 10, 2047);
            scan_digits<<<gridB, 256>>>(pb, pa, rank, hist.as<unsigned>(), B32, 11);
            cudaMemset(hist.p, 0, hb);
            hist_refine<<<gridNG, TG>>>(keys, pa, hist.as<unsigned>(), n32, B32, 10, 0, 1023);
            scan_digits<<<gridB, 256>>>(pa, pb, rank, hist.as<unsigned>(), B32, 10);
            return cudaGetLastError();
        };
        CK(select(kX.as<unsigned>(), pXa.as<unsigned>(), pXb.as<unsigned>(), rX.as<unsigned>()));
        CK(select(kY.as<unsigned>(), pYa.as<unsigned>(), pYb.as<unsigned>(), rY.as<unsigned>()));
        final_count<<<chunks, TG, 4 * (B32 + 1)>>>(kX.as<unsigned>(), kY.as<unsigned>(),
                                                   pXb.as<unsigned>(), pYb.as<unsigned>(),
                                                   cnt.as<unsigned>(), n32, B32);
        CK(cudaGetLastError());
        CK(cudaMemcpy(hCnt.data(), cnt.p, 4 * g * (B + 1), cudaMemcpyDeviceToHost));
        for (unsigned t = 0; t < g; ++t) {
            double s = 0;
            for (int32_t b = 0; b < B; ++b) { s += hCnt[t * (B + 1) + b]; overlap[(a0 + t) * B + b] = s; }
        }
    }
    return 0;
}
