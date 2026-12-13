// overlap_mex.cpp -- K-neighborhood overlaps, column by column, in C++.
//
//   O = overlap_mex(DX, DY, K)
//     DX, DY : N x G (double), distances from G reference points
//              (the distance from a point to itself must be Inf)
//     K      : strictly increasing ranks in [1, N-1]
//     O      : G x B, O(c, b) = #{j : DX(j,c) <= tX_b and DY(j,c) <= tY_b}
//              where t_b = K(b)-th smallest value of the column
//              (= |N_K^X intersect N_K^Y| for distances without ties)
//
// Per column: thresholds by multiselection (O(N log B)), bin of each j by
// binary search (smallest b such that d <= t_b), histogram of
// max(b_X, b_Y), cumulative sum. Columns processed in parallel (std::thread).
//
// Build:  Matlab: mex -O overlap_mex.cpp LINKEXPORTCPP=''
//         Octave: mkoctfile --mex -O2 overlap_mex.cpp
#include "mex.h"
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>
#include "multiselect.hpp"

static void thresholds(const double* col, size_t N, const std::vector<size_t>& k0,
                       std::vector<double>& buf, std::vector<double>& t)
{
    std::copy(col, col + N, buf.begin());
    multiselect(buf.data(), 0, N, k0.data(), 0, k0.size());
    for (size_t b = 0; b < k0.size(); ++b) t[b] = buf[k0[b]];
}

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[])
{
    if (nrhs != 3)
        mexErrMsgIdAndTxt("overlap_mex:nargin", "Usage: O = overlap_mex(DX, DY, K)");
    for (int a = 0; a < 3; ++a)
        if (!mxIsDouble(prhs[a]) || mxIsComplex(prhs[a]) || mxIsSparse(prhs[a]))
            mexErrMsgIdAndTxt("overlap_mex:type", "DX, DY and K must be real, full, double");
    const size_t N = mxGetM(prhs[0]), G = mxGetN(prhs[0]);
    if (mxGetM(prhs[1]) != N || mxGetN(prhs[1]) != G)
        mexErrMsgIdAndTxt("overlap_mex:size", "DX and DY must have the same size");
    const size_t B = mxGetNumberOfElements(prhs[2]);
    const double* Kd = mxGetPr(prhs[2]);
    std::vector<size_t> k0(B);
    for (size_t b = 0; b < B; ++b) {
        double kv = Kd[b];
        if (!(kv >= 1 && kv <= (double)N - 1) || kv != std::floor(kv) || (b && kv <= Kd[b - 1]))
            mexErrMsgIdAndTxt("overlap_mex:K", "K must be strictly increasing integers in [1, N-1]");
        k0[b] = (size_t)kv - 1;
    }
    plhs[0] = mxCreateDoubleMatrix(G, B, mxREAL);
    if (N == 0 || G == 0 || B == 0) return;
    const double* DX = mxGetPr(prhs[0]);
    const double* DY = mxGetPr(prhs[1]);
    double* O = mxGetPr(plhs[0]);

    unsigned nthr = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), (unsigned)G));
    auto work = [&](unsigned th) {
        std::vector<double> buf(N), tx(B), ty(B);
        std::vector<size_t> cnt(B + 1);
        for (size_t c = th; c < G; c += nthr) {
            const double* dx = DX + c * N;
            const double* dy = DY + c * N;
            thresholds(dx, N, k0, buf, tx);
            thresholds(dy, N, k0, buf, ty);
            std::fill(cnt.begin(), cnt.end(), 0);
            for (size_t j = 0; j < N; ++j) {
                size_t bx = std::lower_bound(tx.begin(), tx.end(), dx[j]) - tx.begin();
                size_t by = std::lower_bound(ty.begin(), ty.end(), dy[j]) - ty.begin();
                ++cnt[std::max(bx, by)];
            }
            double s = 0;
            for (size_t b = 0; b < B; ++b) { s += (double)cnt[b]; O[b * G + c] = s; }
        }
    };
    if (nthr == 1) { work(0); return; }
    std::vector<std::thread> pool;
    for (unsigned th = 0; th < nthr; ++th) pool.emplace_back(work, th);
    for (auto& t : pool) t.join();
}
