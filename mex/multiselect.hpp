// multiselect.hpp -- recursive multiple selection (std::nth_element), O(N log B).
// Shared by partition_mex.cpp and overlap_mex.cpp.
#pragma once
#include <algorithm>
#include <cstddef>

// Reorder v[lo, hi) so that v[k[m]] is the k[m]-th smallest value
// (0-based) for every m in [klo, khi); k sorted strictly increasing.
inline void multiselect(double* v, size_t lo, size_t hi,
                        const size_t* k, size_t klo, size_t khi)
{
    while (klo < khi) {
        size_t km = klo + (khi - klo) / 2;
        size_t kk = k[km];
        std::nth_element(v + lo, v + kk, v + hi);
        multiselect(v, lo, kk, k, klo, km);   // recurse on the left (depth O(log B))
        lo = kk + 1;                          // loop on the right
        klo = km + 1;
    }
}
