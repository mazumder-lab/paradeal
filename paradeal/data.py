"""Data preparation: standardization, its check, and synthetic data (Appendix E,
"Generating y with a Given SNR").

The paper assumes every column of X has mean 0 and L2 norm 1 (Section 1); the real datasets of
Section 5 are built this way, and the pair-swap formulas (Section 3.4) rely on equal column
norms. The synthetic experiments of Section 4 use mean 0 and standard deviation 1 instead.
``standardize`` produces either; ``check_standardized`` is asserted by ``fit`` before solving.
"""
from __future__ import annotations

import numpy as np


def _np(X):
    try:
        import torch
        if isinstance(X, torch.Tensor):
            return X.detach().cpu().numpy()
    except ImportError:  # pragma: no cover
        pass
    return np.asarray(X)


def standardize(X, X_test=None, scale="unit_norm", eps=1e-12):
    """Center every column of X to mean 0 and scale it to L2 norm 1 (``scale="unit_norm"``) or
    standard deviation 1 (``scale="unit_std"``). Constant columns become all-zero.

    ``X_test``, if given, gets the training transformation. Returns ``X_std`` or
    ``(X_std, X_test_std)``; float64 numpy arrays."""
    if scale not in ("unit_norm", "unit_std"):
        raise ValueError(f"scale={scale!r} is not allowed; choose 'unit_norm' or 'unit_std'")
    X = np.array(_np(X), dtype=np.float64)
    mean = X.mean(axis=0)
    X -= mean
    norm = np.sqrt((X ** 2).sum(axis=0))
    if scale == "unit_std":
        norm = norm / np.sqrt(X.shape[0])
    const = norm < eps
    norm[const] = 1.0
    X /= norm
    X[:, const] = 0.0
    if X_test is None:
        return X
    Xt = (np.array(_np(X_test), dtype=np.float64) - mean) / norm
    Xt[:, const] = 0.0
    return X, Xt


def center(y, y_test=None):
    """Center y with its own mean (the test response gets the training mean)."""
    y = np.asarray(_np(y), dtype=np.float64)
    m = y.mean()
    return (y - m) if y_test is None else (y - m, np.asarray(_np(y_test), dtype=np.float64) - m)


def check_standardized(X, scale="unit_norm", tol=1e-3):
    """Raise ValueError unless every column of X has |mean| < tol and norm 1 (or std 1) within
    tol. All-zero columns (constant features) are allowed."""
    if scale not in ("unit_norm", "unit_std"):
        raise ValueError(f"scale={scale!r} is not allowed; choose 'unit_norm' or 'unit_std'")
    X = _np(X)
    n = X.shape[0]
    mean = np.abs(X.mean(axis=0, dtype=np.float64)).max() if X.size else 0.0
    nrm = np.sqrt((X.astype(np.float64) ** 2).sum(axis=0))
    if scale == "unit_std":
        nrm = nrm / np.sqrt(n)
    live = nrm > 0
    dev = np.abs(nrm[live] - 1).max() if live.any() else 0.0
    if mean >= tol or dev >= tol:
        what = "L2 norm 1" if scale == "unit_norm" else "standard deviation 1"
        raise ValueError(f"X is not standardized: max |column mean| = {mean:.3g}, max |scale - 1| = {dev:.3g} "
                         f"(need mean 0 and {what} within {tol}). Use paradeal.standardize(X, scale={scale!r}), "
                         f"or pass standardization='none' to skip this check.")
    return True


def column_sq_norm(scale, n):
    """The common squared column norm implied by a standardization (used by pair swaps)."""
    return 1.0 if scale == "unit_norm" else float(n)


def ar1_design(n, p, rho=0.0, rng=None):
    """Gaussian rows with corr(x_i, x_j) = rho^|i - j| (AR(1) across features), unstandardized."""
    rng = np.random.default_rng(rng)
    Z = rng.standard_normal((n, p))
    if rho > 0:
        c = np.sqrt(1 - rho ** 2)
        for j in range(1, p):
            Z[:, j] = rho * Z[:, j - 1] + c * Z[:, j]
    return Z


def make_synthetic(n, p, k_star, snr, rho=0.0, seed=0, scale="unit_norm", n_test=0):
    """Synthetic data as in Algorithm 8 of the paper (Appendix E, "Generating y with a Given SNR").

    X: Gaussian (AR(1) correlated if rho > 0), standardized column-wise (``scale``; Algorithm 8
    uses "unit_std", the Section 5 datasets use "unit_norm"). beta*: k_star standard
    Gaussian entries at random positions. y = X beta* + eps, with eps a Gaussian direction
    rescaled so that ||X beta*||^2 / ||eps||^2 = snr exactly.

    Returns a dict with X, y, beta_star, support, and X_test, y_test when n_test > 0 (test
    noise has the same norm per row as the training noise)."""
    rng = np.random.default_rng(seed)
    Z = ar1_design(n + n_test, p, rho, rng)
    if n_test:
        X, Xt = standardize(Z[:n], Z[n:], scale=scale)
    else:
        X, Xt = standardize(Z, scale=scale), None
    support = np.sort(rng.choice(p, size=k_star, replace=False))
    beta = np.zeros(p)
    beta[support] = rng.standard_normal(k_star)
    mu = X @ beta
    u = rng.standard_normal(n)
    eps = np.linalg.norm(mu) / (np.sqrt(snr) * np.linalg.norm(u)) * u
    out = {"X": X, "y": mu + eps, "beta_star": beta, "support": support}
    if n_test:
        ut = rng.standard_normal(n_test)
        mut = Xt @ beta
        out["X_test"] = Xt
        out["y_test"] = mut + np.linalg.norm(eps) / np.sqrt(n) * np.sqrt(n_test) / np.linalg.norm(ut) * ut
    return out
