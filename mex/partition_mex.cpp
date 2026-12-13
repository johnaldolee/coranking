// partition_mex.cpp -- column-wise multiselection, Matlab/Octave equivalent of
//   np.partition(D, K-1, axis=0)[K-1, :]
//
//   T = partition_mex(D, K)
//     D : N x P (double), K : vector of 1-based ranks in [1, N]
//     T : numel(K) x P, T(b, p) = K(b)-th smallest value of D(:, p)
//
// Algorithm: recursive multiple selection with std::nth_element
// (select the median rank of the list, then recurse left and right
// with the remaining ranks): O(N log B) per column instead of O(N log N).
// Columns are processed in parallel (std::thread).
//
// Build:  Matlab: mex -O partition_mex.cpp LINKEXPORTCPP=''
//         Octave: mkoctfile --mex -O2 partition_mex.cpp
#include "mex.h"
#include <algorithm>
#include <thread>
#include <vector>
#include <cmath>
#include "multiselect.hpp"

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[])
{
    if (nrhs != 2)
        mexErrMsgIdAndTxt("partition_mex:nargin", "Usage: T = partition_mex(D, K)");
    if (!mxIsDouble(prhs[0]) || mxIsComplex(prhs[0]) || mxIsSparse(prhs[0]))
        mexErrMsgIdAndTxt("partition_mex:type", "D must be a real, full, double matrix");
    if (!mxIsDouble(prhs[1]))
        mexErrMsgIdAndTxt("partition_mex:type", "K must be of type double");

    const size_t N = mxGetM(prhs[0]), P = mxGetN(prhs[0]);
    const size_t B = mxGetNumberOfElements(prhs[1]);
    const double* D = mxGetPr(prhs[0]);
    const double* Kd = mxGetPr(prhs[1]);

    // 0-based ranks, sorted, unique; keep the mapping back to the input order
    std::vector<size_t> kin(B);
    for (size_t b = 0; b < B; ++b) {
        double kv = Kd[b];
        if (!(kv >= 1 && kv <= (double)N) || kv != std::floor(kv))
            mexErrMsgIdAndTxt("partition_mex:K", "Ranks K must be integers in [1, N]");
        kin[b] = (size_t)kv - 1;
    }
    std::vector<size_t> ks(kin);
    std::sort(ks.begin(), ks.end());
    ks.erase(std::unique(ks.begin(), ks.end()), ks.end());
    std::vector<size_t> pos(B);  // position of kin[b] in ks
    for (size_t b = 0; b < B; ++b)
        pos[b] = std::lower_bound(ks.begin(), ks.end(), kin[b]) - ks.begin();

    plhs[0] = mxCreateDoubleMatrix(B, P, mxREAL);
    double* T = mxGetPr(plhs[0]);
    if (N == 0 || P == 0 || B == 0) return;

    unsigned nthr = std::max(1u, std::min<unsigned>(std::thread::hardware_concurrency(), (unsigned)P));
    auto work = [&](unsigned t) {
        std::vector<double> buf(N);
        for (size_t p = t; p < P; p += nthr) {
            std::copy(D + p * N, D + (p + 1) * N, buf.begin());
            multiselect(buf.data(), 0, N, ks.data(), 0, ks.size());
            for (size_t b = 0; b < B; ++b)
                T[p * B + b] = buf[ks[pos[b]]];
        }
    };
    if (nthr == 1) { work(0); return; }
    std::vector<std::thread> th;
    for (unsigned t = 0; t < nthr; ++t) th.emplace_back(work, t);
    for (auto& x : th) x.join();
}
