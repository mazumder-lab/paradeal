"""ParaDeAl: Parallel Descent Algorithms for Sparse Statistics.

Implementation of the method of the paper (arXiv:2611.03529, https://arxiv.org/abs/2611.03529),
Deng and Mazumder, "ParaDeAl: Parallel Descent Algorithms for Sparse Statistics".

Solves  min ||y - X b||^2 + lambda1 ||b||_1 + lambda2 ||b||_2^2  s.t. ||b||_0 <= k  for a whole
grid (or list) of hyperparameter configurations at once, as batched tensors on a GPU.

Quick start::

    import paradeal
    d = paradeal.make_synthetic(n=500, p=2000, k_star=20, snr=5)
    res = paradeal.fit(d["X"], d["y"], k=[5, 10, 20], lambda2=[0.01, 0.1])
    print(res.summary())

See ``paradeal.ParaDeAlConfig.describe()`` for every option.
"""
from .config import (ALIASES, FLAT_NAMES, GROUPS, MODES, ActiveSet, Compute, DataCheck, DivergenceGuard,
                     ElasticNet, KKTRefinement, PairSwaps, ParaDeAlConfig, Shrinking, StepSize,
                     SupportSelection, ValueModification)
from .data import ar1_design, center, check_standardized, make_synthetic, standardize
from .grid import ConfigSet, grid, tuples
from .result import Result, SparseCoef
from .solver import fit, objective, refit
from .trajectory import Trajectory

__version__ = "1.0.0"

__all__ = [
    "fit", "refit", "objective", "Trajectory", "ParaDeAlConfig", "grid", "tuples", "ConfigSet", "Result", "SparseCoef",
    "standardize", "center", "check_standardized", "make_synthetic", "ar1_design",
    "Compute", "DataCheck", "Shrinking", "StepSize", "SupportSelection", "ActiveSet", "ValueModification",
    "DivergenceGuard", "KKTRefinement", "PairSwaps", "ElasticNet", "MODES", "GROUPS", "ALIASES", "FLAT_NAMES",
]
