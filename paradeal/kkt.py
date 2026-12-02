"""Experimental optimality re-check after value modification (not used in the paper; off by default).

A configuration violates the check when a feature outside its support has
|dF/db_j| > l1 (1 + margin), i.e. moving that feature off zero would lower F. Violators get
support selection again, warm-started from their current solution, then value modification;
the result is kept only if F drops. A configuration leaves the loop when it passes the check,
when F does not drop, or when its support comes back unchanged.
"""
from __future__ import annotations

import torch

from .active_set import select_active_set
from .support import select_full
from .value_mod import value_modification


def kkt_refine(design, B, ks, l1, l2, etas, s_c, cfg, cd, sig2=None):
    active = torch.ones(B.shape[0], dtype=torch.bool, device=B.device)
    n_viol0 = rounds = improved = 0
    for r in range(cfg.kkt_rounds):
        G = design.grad(B, l2)
        viol = ((B == 0) & (G.abs() > l1[:, None] * (1 + cfg.kkt_margin))).any(1) & active
        del G
        if r == 0:
            n_viol0 = int(viol.sum())
        idx = viol.nonzero().squeeze(1)
        active = active & viol
        if idx.numel() == 0:
            break
        rounds += 1
        B0 = B[idx]
        if s_c:
            Bs, _ = select_active_set(design, ks[idx], l1[idx], l2[idx], etas[idx], s_c, cfg, cd, B0=B0.clone())
        else:
            Bs, _ = select_full(design, ks[idx], l1[idx], l2[idx], etas[idx], cfg, cd, B0=B0.clone())
        Bv, _ = value_modification(design, Bs, ks[idx], l1[idx], l2[idx], cfg, cd, sig2=sig2)
        o_old = design.objective(B0, l1[idx], l2[idx])
        o_new = design.objective(Bv, l1[idx], l2[idx])
        better = torch.isfinite(o_new) & (o_new < o_old * (1 - 1e-7))
        moved = ((Bv != 0) != (B0 != 0)).any(1)
        B[idx[better]] = Bv[better]
        improved += int((better & moved).sum())
        active[idx[~(better & moved)]] = False
    return B, {"kkt_violating_first": n_viol0, "kkt_rounds": rounds, "kkt_improved_steps": improved}
