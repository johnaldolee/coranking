"""Coranking matrix, rank-based quality criteria for dimensionality reduction,
and a scalable Monte-Carlo estimator of R_NX(K) for large N.

The GPU backend lives in :mod:`coranking.gpu` and is imported on demand, since
it needs a compiled native library (see ``gpu/README.md``).
"""
from .matrix import (coranking_matrix, coranking_matrix_from_distances,
                     quality_criteria, rank_matrix)
from .scalable import default_K_grid, rnx_monte_carlo, summarize_overlap

__version__ = "0.1.0"

__all__ = ["coranking_matrix", "coranking_matrix_from_distances", "quality_criteria",
           "rank_matrix", "default_K_grid", "rnx_monte_carlo", "summarize_overlap"]
