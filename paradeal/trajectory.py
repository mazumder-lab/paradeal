"""Recording the support-selection trajectory (option ``support_selection_record_trajectory``).

Used for Appendix N, "Trying Several Supports Before Value Modification". When the option is on,
every k-sparse iterate of support selection is offered to a ``Recorder``: the inner sweeps
(full width, or on the active-set block) and, with the active set, the first full-width update
and the full-width check of every round. Per configuration
it keeps

* the distinct supports visited, in order (an iterate is stored when its support differs from
  the previously stored one, so A -> B -> A gives three entries), with the coefficients and the
  objective F of the first iterate on that support;
* the iterate with the lowest objective F seen (stage-1 objective, before value modification);
* the support-selection output that was passed to value modification ("selected").

Recording only reads the solver's tensors, so results are identical with the option on or off.
A configuration re-solved by the divergence guard keeps only the trajectory of its last solve.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class Trajectory:
    """Support-selection trajectory of one configuration. Supports are sorted column indices;
    values are aligned with them. Objectives are F(b) = ||y - Xb||^2 + l1|b|_1 + l2|b|^2 in the
    working precision."""
    supports: list
    values: list
    objectives: np.ndarray
    lowest_support: np.ndarray
    lowest_values: np.ndarray
    lowest_objective: float
    selected_support: np.ndarray
    selected_values: np.ndarray

    def __len__(self):
        return len(self.supports)

    def last(self, h):
        """The last h distinct supports, most recent first: list of (support, values)."""
        return [(self.supports[-1 - i], self.values[-1 - i]) for i in range(min(h, len(self.supports)))]


def _canon(B, cols, kmax, p):
    """Top-kmax entries of each row as (sorted feature index, value); padding index = p."""
    kk = min(kmax, B.shape[1])
    li = B.abs().topk(kk, dim=1).indices
    val = B.gather(1, li)
    idx = li if cols is None else cols.gather(1, li)
    key = torch.where(val != 0, idx, torch.full_like(idx, p))
    key, o = key.sort(dim=1)
    val = val.gather(1, o)
    if kk < kmax:
        pad = kmax - kk
        key = torch.cat([key, torch.full((key.shape[0], pad), p, dtype=key.dtype, device=key.device)], 1)
        val = torch.cat([val, torch.zeros(val.shape[0], pad, dtype=val.dtype, device=val.device)], 1)
    return key, val


class Recorder:
    """Device-side log of one chunk of C configurations (rows are chunk-local)."""

    def __init__(self, C, kmax, p, device, dtype, yy):
        self.C, self.kmax, self.p, self.yy = C, kmax, p, yy
        self.last = torch.full((C, kmax), -1, dtype=torch.long, device=device)
        self.gen = torch.zeros(C, dtype=torch.long, device=device)
        self.log = []
        self.bk = torch.full((C, kmax), p, dtype=torch.long, device=device)
        self.bv = torch.zeros(C, kmax, dtype=dtype, device=device)
        self.bf = torch.full((C,), float("inf"), dtype=dtype, device=device)
        self.sk = torch.full((C, kmax), p, dtype=torch.long, device=device)
        self.sv = torch.zeros(C, kmax, dtype=dtype, device=device)

    def push(self, rows, B, cols, mask, f):
        """Offer iterates B (m, w) of the chunk rows ``rows`` (m,); ``cols`` maps block columns
        to features (None at full width); only rows with ``mask`` count; f = F - ||y||^2."""
        key, val = _canon(B, cols, self.kmax, self.p)
        f = f.detach()
        new = mask & (key != self.last[rows]).any(1)
        if bool(new.any()):
            r = rows[new]
            self.last[r] = key[new]
            self.log.append((r.clone(), key[new].clone(), val[new].clone(), f[new].clone(), self.gen[r].clone()))
        better = mask & (f < self.bf[rows])
        if bool(better.any()):
            r = rows[better]
            self.bk[r], self.bv[r], self.bf[r] = key[better], val[better], f[better]

    def reset(self, rows):
        """Forget the trajectory of these rows (before the divergence guard re-solves them)."""
        self.gen[rows] += 1
        self.last[rows] = -1
        self.bf[rows] = float("inf")

    def set_selected(self, rows, B):
        key, val = _canon(B, None, self.kmax, self.p)
        self.sk[rows], self.sv[rows] = key, val

    def export(self):
        """List of C Trajectory objects (chunk order)."""
        p, yy = self.p, self.yy
        gen = self.gen.cpu().numpy()
        per = [([], [], []) for _ in range(self.C)]
        for r, key, val, f, g in self.log:
            r, key, val, f, g = r.cpu().numpy(), key.cpu().numpy(), val.double().cpu().numpy(), \
                f.double().cpu().numpy(), g.cpu().numpy()
            for j in range(len(r)):
                if g[j] != gen[r[j]]:
                    continue
                m = key[j] < p
                per[r[j]][0].append(key[j][m])
                per[r[j]][1].append(val[j][m])
                per[r[j]][2].append(f[j] + yy)
        bk, bv, bf = self.bk.cpu().numpy(), self.bv.double().cpu().numpy(), self.bf.double().cpu().numpy()
        sk, sv = self.sk.cpu().numpy(), self.sv.double().cpu().numpy()
        out = []
        for c in range(self.C):
            mb, ms = bk[c] < p, (sk[c] < p) & (sv[c] != 0)
            out.append(Trajectory(per[c][0], per[c][1], np.array(per[c][2]), bk[c][mb], bv[c][mb],
                                  float(bf[c] + yy), sk[c][ms], sv[c][ms]))
        return out
