// rnx_overlap_gpu_mex.cpp -- Matlab/Octave gateway to rnx_gpu_overlap (Metal or CUDA).
//
//   O = rnx_overlap_gpu_mex(Xt, Yt, rows, Ks)
//     Xt : D x N single (= X'), Yt : d x N single (= Y')
//     rows : 1-based row indices (M), Ks : strictly increasing ranks
//     O : M x B, O(a, b) = |N_{Ks(b)}^X(rows(a)) intersect N_{Ks(b)}^Y(rows(a))|
//   name = rnx_overlap_gpu_mex()  returns the device name.
//
// Build (macOS, after building librnx_metal.dylib, see README.md):
//   Octave: mkoctfile --mex rnx_overlap_gpu_mex.cpp -L. -lrnx_metal -Wl,-rpath,@loader_path
//   Matlab: mex rnx_overlap_gpu_mex.cpp -L. -lrnx_metal LINKEXPORTCPP='' LDFLAGS='$LDFLAGS -Wl,-rpath,@loader_path'
// Linux/CUDA: replace -lrnx_metal with -lrnx_cuda and @loader_path with '$ORIGIN'
//   (Matlab: mexcuda is not needed, the library is already compiled by nvcc).
#include "mex.h"
#include <cstdint>
#include <vector>
#include "rnx_gpu.h"

void mexFunction(int nlhs, mxArray* plhs[], int nrhs, const mxArray* prhs[])
{
    if (nrhs == 0) { plhs[0] = mxCreateString(rnx_gpu_device_name()); return; }
    if (nrhs != 4) mexErrMsgIdAndTxt("rnx_gpu:nargin", "Usage: O = rnx_overlap_gpu_mex(Xt, Yt, rows, Ks)");
    if (!mxIsSingle(prhs[0]) || !mxIsSingle(prhs[1]) || mxIsComplex(prhs[0]) || mxIsComplex(prhs[1]))
        mexErrMsgIdAndTxt("rnx_gpu:type", "Xt and Yt must be real single matrices (D x N)");
    if (!mxIsDouble(prhs[2]) || !mxIsDouble(prhs[3]))
        mexErrMsgIdAndTxt("rnx_gpu:type", "rows and Ks must be of type double");

    const int64_t D = mxGetM(prhs[0]), N = mxGetN(prhs[0]);
    const int64_t d = mxGetM(prhs[1]);
    if ((int64_t)mxGetN(prhs[1]) != N) mexErrMsgIdAndTxt("rnx_gpu:size", "Xt and Yt must have the same number of columns N");
    const int64_t M = mxGetNumberOfElements(prhs[2]);
    const int32_t B = (int32_t)mxGetNumberOfElements(prhs[3]);

    std::vector<int64_t> rows(M), Ks(B);
    const double* r = mxGetPr(prhs[2]);
    const double* k = mxGetPr(prhs[3]);
    for (int64_t a = 0; a < M; ++a) rows[a] = (int64_t)r[a] - 1;
    for (int32_t b = 0; b < B; ++b) Ks[b] = (int64_t)k[b];

    std::vector<double> o((size_t)M * B);  // row-major (C order)
    char err[512] = {0};
    int rc = rnx_gpu_overlap((const float*)mxGetData(prhs[0]), (const float*)mxGetData(prhs[1]),
                             N, (int32_t)D, (int32_t)d, rows.data(), M, Ks.data(), B,
                             o.data(), err, sizeof(err));
    if (rc) mexErrMsgIdAndTxt("rnx_gpu:run", "rnx_gpu_overlap (%d): %s", rc, err);

    plhs[0] = mxCreateDoubleMatrix(M, B, mxREAL);
    double* O = mxGetPr(plhs[0]);
    for (int64_t a = 0; a < M; ++a)
        for (int32_t b = 0; b < B; ++b) O[b * M + a] = o[a * B + b];
}
