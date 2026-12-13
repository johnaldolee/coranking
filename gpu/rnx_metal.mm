// rnx_metal.mm -- Metal backend (Apple Silicon) of rnx_gpu_overlap (see rnx_gpu.h).
//
// The kernels are compiled at run time (newLibraryWithSource): the offline
// "metal" tool is not needed. Unified memory: shared buffers, no copies.
//
// Build (shared library, for Python/ctypes and the MEX):
//   clang++ -O2 -std=c++17 -fobjc-arc -mmacosx-version-min=13.0 -shared \
//           -install_name @rpath/librnx_metal.dylib -o librnx_metal.dylib rnx_metal.mm \
//           -framework Metal -framework Foundation
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstring>
#include <string>
#include <vector>
#include "rnx_gpu.h"

static const char* kSource = R"MSL(
#include <metal_stdlib>
using namespace metal;

constant uint NDIG = 2048;     // 2^11 bins per pass
constant uint TG = 256;        // threads per threadgroup
constant uint CH = 4096;       // elements per threadgroup (kernels with a local histogram)

// 1. Distances -> uint32 keys (the point itself gets +inf).
kernel void dist_keys(const device float* X [[buffer(0)]],
                      const device uint* rowsG [[buffer(1)]],
                      device uint* keys [[buffer(2)]],
                      constant uint& N [[buffer(3)]],
                      constant uint& D [[buffer(4)]],
                      uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, g = gid.y;
    if (j >= N) return;
    uint i = rowsG[g];
    const device float* xi = X + (ulong)i * D;
    const device float* xj = X + (ulong)j * D;
    float s = 0.0f;
    // explicit fma: same rounding in Metal and CUDA (and in the tests' CPU reference)
    for (uint k = 0; k < D; ++k) { float t = xj[k] - xi[k]; s = fma(t, t, s); }
    keys[g * N + j] = (j == i) ? 0x7f800000u : as_type<uint>(s);
}

kernel void zero_u32(device uint* a [[buffer(0)]], constant uint& n [[buffer(1)]],
                     uint t [[thread_position_in_grid]])
{
    if (t < n) a[t] = 0;
}

// 2a. First radix pass: a single group (empty prefix), local histogram.
kernel void hist_first(const device uint* keys [[buffer(0)]],
                       device atomic_uint* hist [[buffer(1)]],
                       constant uint& N [[buffer(2)]],
                       constant uint& B [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint loc[NDIG];
    for (uint t = tid; t < NDIG; t += TG) atomic_store_explicit(&loc[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint g = tg.y, j0 = tg.x * CH, j1 = min(N, j0 + CH);
    for (uint j = j0 + tid; j < j1; j += TG)
        atomic_fetch_add_explicit(&loc[keys[g * N + j] >> 21], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device atomic_uint* h = hist + (ulong)g * B * NDIG;   // group b = 0
    for (uint t = tid; t < NDIG; t += TG) {
        uint c = atomic_load_explicit(&loc[t], memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(&h[t], c, memory_order_relaxed);
    }
}

// First b such that a[b] >= v (a sorted, length B).
inline uint lower_bound_u(const device uint* a, uint B, uint v)
{
    uint lo = 0, hi = B;
    while (lo < hi) { uint mid = (lo + hi) >> 1; if (a[mid] < v) lo = mid + 1; else hi = mid; }
    return lo;
}

// 2b. Subsequent passes: only elements whose prefix matches a still
//     undecided threshold are counted (few of them: global atomics).
kernel void hist_refine(const device uint* keys [[buffer(0)]],
                        const device uint* prefix [[buffer(1)]],
                        device atomic_uint* hist [[buffer(2)]],
                        constant uint& N [[buffer(3)]],
                        constant uint& B [[buffer(4)]],
                        constant uint& prevShift [[buffer(5)]],
                        constant uint& shift [[buffer(6)]],
                        constant uint& mask [[buffer(7)]],
                        uint2 gid [[thread_position_in_grid]])
{
    uint j = gid.x, g = gid.y;
    if (j >= N) return;
    uint key = keys[g * N + j];
    uint pref = key >> prevShift;
    const device uint* P = prefix + g * B;
    uint lb = lower_bound_u(P, B, pref);
    if (lb < B && P[lb] == pref)
        atomic_fetch_add_explicit(&hist[((ulong)g * B + lb) * NDIG + ((key >> shift) & mask)],
                                  1u, memory_order_relaxed);
}

// 2c. For each threshold b: find the digit containing the residual rank.
kernel void scan_digits(const device uint* prefIn [[buffer(0)]],
                        device uint* prefOut [[buffer(1)]],
                        device uint* rank [[buffer(2)]],
                        const device uint* hist [[buffer(3)]],
                        constant uint& B [[buffer(4)]],
                        constant uint& nbits [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]])
{
    uint b = gid.x, g = gid.y;
    if (b >= B) return;
    uint idx = g * B + b, p = prefIn[idx], grp = b;
    while (grp > 0 && prefIn[g * B + grp - 1] == p) --grp;   // first b of the group
    const device uint* h = hist + ((ulong)g * B + grp) * NDIG;
    uint r = rank[idx], cum = 0, dg = 0, nd = 1u << nbits;
    for (; dg < nd; ++dg) { uint c = h[dg]; if (cum + c > r) break; cum += c; }
    prefOut[idx] = (p << nbits) | dg;
    rank[idx] = r - cum;
}

// 3. Grid bins and histogram of max(b_X, b_Y).
kernel void final_count(const device uint* kx [[buffer(0)]],
                        const device uint* ky [[buffer(1)]],
                        const device uint* tx [[buffer(2)]],
                        const device uint* ty [[buffer(3)]],
                        device atomic_uint* cnt [[buffer(4)]],
                        constant uint& N [[buffer(5)]],
                        constant uint& B [[buffer(6)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint loc[4096];
    for (uint t = tid; t <= B; t += TG) atomic_store_explicit(&loc[t], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint g = tg.y, j0 = tg.x * CH, j1 = min(N, j0 + CH);
    const device uint* TX = tx + g * B;
    const device uint* TY = ty + g * B;
    for (uint j = j0 + tid; j < j1; j += TG) {
        uint bx = lower_bound_u(TX, B, kx[g * N + j]);
        uint by = lower_bound_u(TY, B, ky[g * N + j]);
        atomic_fetch_add_explicit(&loc[max(bx, by)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = tid; t <= B; t += TG) {
        uint c = atomic_load_explicit(&loc[t], memory_order_relaxed);
        if (c) atomic_fetch_add_explicit(&cnt[g * (B + 1) + t], c, memory_order_relaxed);
    }
}
)MSL";

namespace {
const uint32_t NDIG = 2048, TG = 256, CH = 4096;

struct Ctx {
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    id<MTLComputePipelineState> dist, zero, hfirst, hrefine, scan, fin;
    std::string err;
    bool ok = false;
};

Ctx& ctx()
{
    static Ctx c;
    static bool init = false;
    if (init) return c;
    init = true;
    @autoreleasepool {
        c.dev = MTLCreateSystemDefaultDevice();
        if (!c.dev) { c.err = "no Metal device"; return c; }
        c.q = [c.dev newCommandQueue];
        MTLCompileOptions* opt = [MTLCompileOptions new];
        if (@available(macOS 15.0, *)) opt.mathMode = MTLMathModeSafe;
        else {
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
            opt.fastMathEnabled = NO;
#pragma clang diagnostic pop
        }
        NSError* e = nil;
        id<MTLLibrary> lib = [c.dev newLibraryWithSource:@(kSource) options:opt error:&e];
        if (!lib) { c.err = std::string("Metal compilation: ") + e.localizedDescription.UTF8String; return c; }
        auto mk = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = [lib newFunctionWithName:@(name)];
            NSError* e2 = nil;
            id<MTLComputePipelineState> p = [c.dev newComputePipelineStateWithFunction:f error:&e2];
            if (!p) c.err = std::string("pipeline ") + name;
            return p;
        };
        c.dist = mk("dist_keys"); c.zero = mk("zero_u32"); c.hfirst = mk("hist_first");
        c.hrefine = mk("hist_refine"); c.scan = mk("scan_digits"); c.fin = mk("final_count");
        c.ok = c.err.empty();
    }
    return c;
}

void seterr(char* err, int32_t n, const std::string& s)
{
    if (err && n > 0) { std::strncpy(err, s.c_str(), n - 1); err[n - 1] = 0; }
}

id<MTLBuffer> buf(id<MTLDevice> d, size_t bytes)
{
    return [d newBufferWithLength:std::max<size_t>(bytes, 4) options:MTLResourceStorageModeShared];
}
}  // namespace

extern "C" const char* rnx_gpu_device_name(void)
{
    static std::string name;
    Ctx& c = ctx();
    name = c.dev ? std::string("Metal: ") + c.dev.name.UTF8String : std::string("Metal: unavailable");
    return name.c_str();
}

extern "C" int rnx_gpu_overlap(const float* X, const float* Y, int64_t N, int32_t D, int32_t d,
                               const int64_t* rows, int64_t M, const int64_t* Ks, int32_t B,
                               double* overlap, char* err, int32_t errlen)
{
    Ctx& c = ctx();
    if (!c.ok) { seterr(err, errlen, c.err); return 1; }
    if (N < 3 || B < 1 || B > 4095 || D < 1 || d < 1) { seterr(err, errlen, "invalid arguments"); return 2; }
    for (int32_t b = 0; b < B; ++b)
        if (Ks[b] < 1 || Ks[b] > N - 2 || (b && Ks[b] <= Ks[b - 1])) {
            seterr(err, errlen, "Ks must be strictly increasing in [1, N-2]"); return 2;
        }
    for (int64_t a = 0; a < M; ++a)
        if (rows[a] < 0 || rows[a] >= N) { seterr(err, errlen, "row index out of range"); return 2; }

    @autoreleasepool {
        id<MTLDevice> dev = c.dev;
        // batch size: at most ~1 GB of buffers, and G*N < 2^31
        size_t perRow = 8 * (size_t)N + 4 * (size_t)B * NDIG + 32 * (size_t)B;
        int64_t G = std::max<int64_t>(1, std::min<int64_t>({M, (int64_t)((1ull << 30) / perRow),
                                                            (int64_t)((1ull << 31) / N), 1024}));
        const uint32_t n32 = (uint32_t)N, B32 = (uint32_t)B;
        id<MTLBuffer> bX = [dev newBufferWithBytes:X length:sizeof(float) * N * D options:MTLResourceStorageModeShared];
        id<MTLBuffer> bY = [dev newBufferWithBytes:Y length:sizeof(float) * N * d options:MTLResourceStorageModeShared];
        id<MTLBuffer> bRows = buf(dev, 4 * G), kX = buf(dev, 4 * G * N), kY = buf(dev, 4 * G * N);
        id<MTLBuffer> pXa = buf(dev, 4 * G * B), pXb = buf(dev, 4 * G * B), rX = buf(dev, 4 * G * B);
        id<MTLBuffer> pYa = buf(dev, 4 * G * B), pYb = buf(dev, 4 * G * B), rY = buf(dev, 4 * G * B);
        id<MTLBuffer> hist = buf(dev, 4 * (size_t)G * B * NDIG), cnt = buf(dev, 4 * G * (B + 1));
        if (!bX || !bY || !kX || !kY || !hist) { seterr(err, errlen, "GPU allocation failed"); return 3; }
        const uint32_t uD = (uint32_t)D, ud = (uint32_t)d;

        for (int64_t a0 = 0; a0 < M; a0 += G) {
            const uint32_t g = (uint32_t)std::min<int64_t>(G, M - a0);
            uint32_t* rg = (uint32_t*)bRows.contents;
            for (uint32_t t = 0; t < g; ++t) rg[t] = (uint32_t)rows[a0 + t];
            for (id<MTLBuffer> p : {pXa, pYa}) std::memset(p.contents, 0, 4 * g * B);
            for (id<MTLBuffer> r : {rX, rY}) {
                uint32_t* rr = (uint32_t*)r.contents;
                for (uint32_t t = 0; t < g; ++t)
                    for (int32_t b = 0; b < B; ++b) rr[t * B + b] = (uint32_t)(Ks[b] - 1);
            }
            std::memset(cnt.contents, 0, 4 * g * (B + 1));

            id<MTLCommandBuffer> cb = [c.q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];  // serialized dispatches
            MTLSize tg1 = MTLSizeMake(TG, 1, 1);
            MTLSize gridNG = MTLSizeMake(N, g, 1);
            MTLSize chunks = MTLSizeMake((N + CH - 1) / CH, g, 1);

            auto distk = [&](id<MTLBuffer> src, id<MTLBuffer> keys, const uint32_t* dim) {
                [enc setComputePipelineState:c.dist];
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:bRows offset:0 atIndex:1];
                [enc setBuffer:keys offset:0 atIndex:2];
                [enc setBytes:&n32 length:4 atIndex:3];
                [enc setBytes:dim length:4 atIndex:4];
                [enc dispatchThreads:gridNG threadsPerThreadgroup:tg1];
            };
            auto zero_hist = [&]() {
                uint32_t n = g * B32 * NDIG;
                [enc setComputePipelineState:c.zero];
                [enc setBuffer:hist offset:0 atIndex:0];
                [enc setBytes:&n length:4 atIndex:1];
                [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:tg1];
            };
            auto scank = [&](id<MTLBuffer> in, id<MTLBuffer> out, id<MTLBuffer> rank, uint32_t nbits) {
                [enc setComputePipelineState:c.scan];
                [enc setBuffer:in offset:0 atIndex:0];
                [enc setBuffer:out offset:0 atIndex:1];
                [enc setBuffer:rank offset:0 atIndex:2];
                [enc setBuffer:hist offset:0 atIndex:3];
                [enc setBytes:&B32 length:4 atIndex:4];
                [enc setBytes:&nbits length:4 atIndex:5];
                [enc dispatchThreads:MTLSizeMake(B, g, 1) threadsPerThreadgroup:MTLSizeMake(std::min<uint32_t>(B32, 256), 1, 1)];
            };
            auto refine = [&](id<MTLBuffer> keys, id<MTLBuffer> pref, uint32_t prevShift, uint32_t shift, uint32_t mask) {
                [enc setComputePipelineState:c.hrefine];
                [enc setBuffer:keys offset:0 atIndex:0];
                [enc setBuffer:pref offset:0 atIndex:1];
                [enc setBuffer:hist offset:0 atIndex:2];
                [enc setBytes:&n32 length:4 atIndex:3];
                [enc setBytes:&B32 length:4 atIndex:4];
                [enc setBytes:&prevShift length:4 atIndex:5];
                [enc setBytes:&shift length:4 atIndex:6];
                [enc setBytes:&mask length:4 atIndex:7];
                [enc dispatchThreads:gridNG threadsPerThreadgroup:tg1];
            };
            // radix selection: final thresholds in pb (a -> b -> a -> b)
            auto select = [&](id<MTLBuffer> keys, id<MTLBuffer> pa, id<MTLBuffer> pb, id<MTLBuffer> rank) {
                zero_hist();
                [enc setComputePipelineState:c.hfirst];
                [enc setBuffer:keys offset:0 atIndex:0];
                [enc setBuffer:hist offset:0 atIndex:1];
                [enc setBytes:&n32 length:4 atIndex:2];
                [enc setBytes:&B32 length:4 atIndex:3];
                [enc dispatchThreadgroups:chunks threadsPerThreadgroup:tg1];
                scank(pa, pb, rank, 11);                    // bits 31..21
                zero_hist(); refine(keys, pb, 21, 10, 2047);
                scank(pb, pa, rank, 11);                    // bits 20..10
                zero_hist(); refine(keys, pa, 10, 0, 1023);
                scank(pa, pb, rank, 10);                    // bits 9..0
            };

            distk(bX, kX, &uD);
            distk(bY, kY, &ud);
            select(kX, pXa, pXb, rX);
            select(kY, pYa, pYb, rY);
            [enc setComputePipelineState:c.fin];
            [enc setBuffer:kX offset:0 atIndex:0];
            [enc setBuffer:kY offset:0 atIndex:1];
            [enc setBuffer:pXb offset:0 atIndex:2];
            [enc setBuffer:pYb offset:0 atIndex:3];
            [enc setBuffer:cnt offset:0 atIndex:4];
            [enc setBytes:&n32 length:4 atIndex:5];
            [enc setBytes:&B32 length:4 atIndex:6];
            [enc dispatchThreadgroups:chunks threadsPerThreadgroup:tg1];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.error) { seterr(err, errlen, std::string("Metal execution: ") + cb.error.localizedDescription.UTF8String); return 4; }

            const uint32_t* cn = (const uint32_t*)cnt.contents;
            for (uint32_t t = 0; t < g; ++t) {
                double s = 0;
                for (int32_t b = 0; b < B; ++b) { s += cn[t * (B + 1) + b]; overlap[(a0 + t) * B + b] = s; }
            }
        }
    }
    return 0;
}
