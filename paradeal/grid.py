"""Collections of hyperparameter configurations: grid search and tuple search (Section 2.4).

A configuration is c = (k, lambda1, lambda2, eta, beta_0). ``grid`` builds the cross product
of per-hyperparameter value lists, with k as the outermost dimension as in the paper's tensor
B of shape (C_k x C_l1 x C_l2 x C_eta x C_beta x p). ``tuples`` takes an explicit list of
configurations. Both return a :class:`ConfigSet`.

Conventions: ``k = 0`` means no cardinality constraint (only for mode L1L2); ``eta = nan``
means "choose the step size automatically" (Section 3.3); ``init = -1`` means start from
beta = 0, otherwise it indexes the rows of the ``inits`` array passed to ``fit``.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass
class ConfigSet:
    k: np.ndarray        # int64 (C,)
    lambda1: np.ndarray  # float64 (C,)
    lambda2: np.ndarray  # float64 (C,)
    eta: np.ndarray      # float64 (C,), nan = automatic
    init: np.ndarray     # int64 (C,), -1 = zeros
    shape: Optional[tuple] = None   # grid shape (C_k, C_l1, C_l2, C_eta, C_init), None for tuples

    def __post_init__(self):
        C = len(self.k)
        for name in ("lambda1", "lambda2", "eta", "init"):
            if len(getattr(self, name)) != C:
                raise ValueError(f"ConfigSet: '{name}' has length {len(getattr(self, name))}, expected {C}")
        if np.any(self.k < 0):
            raise ValueError("ConfigSet: k must be >= 0")
        if np.any(self.lambda1 < 0) or np.any(self.lambda2 < 0):
            raise ValueError("ConfigSet: lambda1 and lambda2 must be >= 0")
        if np.any(~np.isnan(self.eta) & (self.eta <= 0)):
            raise ValueError("ConfigSet: eta must be > 0 (or nan for automatic)")

    def __len__(self):
        return len(self.k)

    def subset(self, rows) -> "ConfigSet":
        rows = np.asarray(rows)
        return ConfigSet(self.k[rows], self.lambda1[rows], self.lambda2[rows], self.eta[rows], self.init[rows])

    def as_records(self):
        return [{"k": int(k), "lambda1": float(a), "lambda2": float(b), "eta": float(e), "init": int(i)}
                for k, a, b, e, i in zip(self.k, self.lambda1, self.lambda2, self.eta, self.init)]

    def reshape(self, values):
        """Reshape a per-configuration array (C, ...) to the grid shape (grid search only)."""
        if self.shape is None:
            raise ValueError("reshape is only defined for a grid")
        values = np.asarray(values)
        return values.reshape(self.shape + values.shape[1:])


def _as_int(v, name):
    """Integer array from ``v``; a non-integer value raises ValueError instead of being truncated."""
    v = np.atleast_1d(np.asarray(v, dtype=np.float64))
    if np.any(~np.isfinite(v)) or np.any(v != np.round(v)):
        raise ValueError(f"{name} must contain integers, got {v[(~np.isfinite(v)) | (v != np.round(v))][:5].tolist()}")
    return v.astype(np.int64)


def _arr(v, default, dtype, name="value"):
    if v is None:
        v = [default]
    if np.issubdtype(dtype, np.integer):
        return _as_int(v, name)
    v = np.atleast_1d(np.asarray(v, dtype=np.float64))
    return v.astype(dtype)


def grid(k=None, lambda1=None, lambda2=None, eta=None, init=None) -> ConfigSet:
    """Cross product of the given values (grid search). Missing dimensions get one default
    value: k = 0, lambda1 = 0, lambda2 = 0, eta = automatic, init = zeros."""
    ks = _arr(k, 0, np.int64, "k")
    l1s = _arr(lambda1, 0.0, np.float64)
    l2s = _arr(lambda2, 0.0, np.float64)
    etas = _arr(eta, np.nan, np.float64)
    inits = _arr(init, -1, np.int64, "init")
    rows = list(itertools.product(ks, l1s, l2s, etas, inits))
    cols = list(zip(*rows))
    return ConfigSet(np.array(cols[0], dtype=np.int64), np.array(cols[1]), np.array(cols[2]),
                     np.array(cols[3]), np.array(cols[4], dtype=np.int64),
                     shape=(len(ks), len(l1s), len(l2s), len(etas), len(inits)))


def tuples(configs: Sequence = None, *, k=None, lambda1=None, lambda2=None, eta=None, init=None) -> ConfigSet:
    """An explicit list of configurations (tuple search).

    Either a sequence of dicts with keys among k, lambda1, lambda2, eta, init, or equal-length
    arrays given by keyword (scalars are broadcast)."""
    if configs is not None:
        recs = list(configs)
        get = lambda key, d: np.array([r.get(key, d) if isinstance(r, dict) else d for r in recs])
        if recs and not isinstance(recs[0], dict):
            raise TypeError("tuples(): pass a list of dicts, or arrays by keyword")
        return ConfigSet(_as_int(get("k", 0), "k"), get("lambda1", 0.0).astype(np.float64),
                         get("lambda2", 0.0).astype(np.float64), get("eta", np.nan).astype(np.float64),
                         _as_int(get("init", -1), "init"))
    arrs = {"k": k, "lambda1": lambda1, "lambda2": lambda2, "eta": eta, "init": init}
    C = max((np.size(v) for v in arrs.values() if v is not None), default=0)
    defaults = {"k": 0, "lambda1": 0.0, "lambda2": 0.0, "eta": np.nan, "init": -1}
    out = {}
    for key, v in arrs.items():
        v = np.atleast_1d(np.asarray(defaults[key] if v is None else v, dtype=np.float64))
        if v.size == 1:
            v = np.full(C, v[0])
        if v.size != C:
            raise ValueError(f"tuples(): '{key}' has length {v.size}, expected {C}")
        out[key] = v
    return ConfigSet(_as_int(out["k"], "k"), out["lambda1"], out["lambda2"], out["eta"],
                     _as_int(out["init"], "init"))


def as_configset(configs) -> ConfigSet:
    if isinstance(configs, ConfigSet):
        return configs
    if isinstance(configs, dict):
        return grid(**configs)
    return tuples(configs)
