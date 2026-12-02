"""Solver output: sparse coefficient rows and per-configuration diagnostics."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .grid import ConfigSet


class SparseCoef:
    """Coefficient vectors of C configurations stored as (row, column, value) triplets.

    Dense (C, p) matrices do not fit in memory at the largest grids, so rows are densified a
    block at a time when needed."""

    def __init__(self, C, p, rows, cols, vals):
        self.C, self.p = int(C), int(p)
        rows, cols, vals = np.asarray(rows), np.asarray(cols), np.asarray(vals)
        order = np.argsort(rows, kind="stable")
        self.rows, self.cols, self.vals = rows[order], cols[order], vals[order]
        self.start = np.searchsorted(self.rows, np.arange(self.C + 1))

    def __len__(self):
        return self.C

    @property
    def shape(self):
        return (self.C, self.p)

    def row(self, c):
        """(column indices, values) of configuration c."""
        a, b = self.start[c], self.start[c + 1]
        return self.cols[a:b], self.vals[a:b]

    def nnz(self):
        """Support size of every configuration."""
        return np.diff(self.start)

    def select(self, sel) -> "SparseCoef":
        sel = np.asarray(sel)
        parts = [np.arange(self.start[r], self.start[r + 1]) for r in sel]
        take = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        new_rows = np.repeat(np.arange(len(sel)), [len(q) for q in parts])
        return SparseCoef(len(sel), self.p, new_rows, self.cols[take], self.vals[take])

    def dense(self, a=0, b=None, dtype=np.float64):
        """Rows a..b-1 as a dense numpy array."""
        b = self.C if b is None else min(b, self.C)
        lo, hi = self.start[a], self.start[b]
        out = np.zeros((b - a, self.p), dtype=dtype)
        out[self.rows[lo:hi] - a, self.cols[lo:hi]] = self.vals[lo:hi]
        return out

    def torch_dense(self, a=0, b=None, device="cpu", dtype=None):
        import torch
        b = self.C if b is None else min(b, self.C)
        dtype = torch.float64 if dtype is None else dtype
        lo, hi = self.start[a], self.start[b]
        out = torch.zeros(b - a, self.p, dtype=dtype, device=device)
        r = torch.as_tensor(self.rows[lo:hi] - a, device=device, dtype=torch.long)
        c = torch.as_tensor(self.cols[lo:hi], device=device, dtype=torch.long)
        out[r, c] = torch.as_tensor(self.vals[lo:hi], dtype=dtype, device=device)
        return out

    def to_scipy(self):
        from scipy import sparse
        return sparse.csr_matrix((self.vals, (self.rows, self.cols)), shape=(self.C, self.p))

    @staticmethod
    def from_dense(B):
        B = np.asarray(B)
        r, c = np.nonzero(B)
        return SparseCoef(B.shape[0], B.shape[1], r, c, B[r, c])


@dataclass
class Result:
    """Output of :func:`paradeal.fit`. Every per-configuration array is in the order of
    ``configs`` (the order the configurations were given in)."""
    coef: SparseCoef
    configs: ConfigSet
    mode: str
    objective: np.ndarray                 # F(beta) in float64
    support_size: np.ndarray
    eta: np.ndarray                       # support-selection step used (nan for L1L2)
    runtime_s: float                      # wall time, configurations -> final coefficients
    timings: dict = field(default_factory=dict)
    peak_memory_bytes: Optional[int] = None      # peak device memory above the resident data
    resident_memory_bytes: Optional[int] = None
    chunk_size: int = 0
    sigma_max_sq: float = float("nan")
    info: list = field(default_factory=list)     # per-chunk solver diagnostics
    objective_before_swaps: Optional[np.ndarray] = None
    trajectory: Optional[list] = None     # list of paradeal.Trajectory (support_selection_record_trajectory=True)

    def dense(self):
        """All coefficients as a dense (C, p) numpy array."""
        return self.coef.dense()

    def supports(self):
        """Support (sorted column indices) of every configuration."""
        return [np.sort(self.coef.row(c)[0]) for c in range(self.coef.C)]

    def summary(self) -> str:
        return (f"ParaDeAl {self.mode}: {len(self.configs)} configurations, {self.runtime_s:.3f} s, "
                f"chunk {self.chunk_size}, median support {np.median(self.support_size):.0f}, "
                f"objective range [{self.objective.min():.4g}, {self.objective.max():.4g}]")
