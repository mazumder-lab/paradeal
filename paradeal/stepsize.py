"""Learning-rate selection (Section 3.3).

``ladder_eta``: the parallel search for the largest stable step. The ladder is anchored at the
safe step eta_0 = 1 / (2 (sigma_max^2(X) + l2)) = 1/L_0 and climbs geometrically
(eta_0 * ratio^j). Every rung runs ``probe_iters`` support-selection iterations from beta = 0,
all rungs and configurations at once; a rung passes if its objective is finite and no worse
than eta_0's, and the largest passing rung is chosen. The limit depends on (k, l2) but not on
l1, so by default one probe is run per distinct (k, l2) and shared (Appendix H, "Amortizing
Learning Rate Selection").

``fraction_eta``: the fixed step eta_fraction / (sigma_max^2(X) + l2) = eta_fraction * 2/L_0.
"""
from __future__ import annotations

import torch

from .ops import Block, Design, hard_k


def fraction_eta(sig2, l2, fraction=0.9):
    return fraction / (sig2 + l2)


def ladder_eta(design: Design, ks, l1, l2, sig2, cfg):
    """Largest stable eta per configuration. Returns (etas, info)."""
    dev, p = design.device, design.p
    if cfg.eta_share == "k_l2":
        keys = torch.stack([ks.to(torch.float64), l2.to(torch.float64)], 1)
        uniq, inv = torch.unique(keys, dim=0, return_inverse=True)
        U = uniq.shape[0]
        first = torch.full((U,), len(ks), device=dev, dtype=torch.long)
        first.scatter_reduce_(0, inv, torch.arange(len(ks), device=dev), reduce="amin")
    else:
        U = len(ks)
        inv = first = torch.arange(U, device=dev)
    L = cfg.ladder_size
    k_u, l2_u, l1_u = ks[first], l2[first], l1[first]
    eta0 = 1.0 / (2.0 * (sig2 + l2_u))
    mult = torch.tensor([cfg.ladder_ratio ** j for j in range(L)], device=dev, dtype=design.dtype)
    k_r = k_u.repeat_interleave(L)
    l1_r = l1_u.repeat_interleave(L)
    l2_r = l2_u.repeat_interleave(L)
    eta_r = (eta0[:, None] * mult[None, :]).reshape(-1)
    obj = torch.empty(U * L, device=dev, dtype=design.dtype)
    rows = max(1, cfg.mem_budget_bytes // (design.XT.element_size() * 6 * p))
    for a in range(0, U * L, rows):
        sl = slice(a, a + rows)
        k_max = int(k_r[sl].max())
        B = torch.zeros(eta_r[sl].shape[0], p, device=dev, dtype=design.dtype)
        for _ in range(cfg.probe_iters):
            B = hard_k(design.step(B, eta_r[sl], l1_r[sl], l2_r[sl], ridge=cfg.ss_ridge), k_r[sl], k_max)
        obj[sl] = design.objective(B, l1_r[sl], l2_r[sl])
        del B
    obj = obj.view(U, L)
    ok = torch.isfinite(obj) & (obj <= obj[:, :1] * (1 + 1e-6))
    pick = torch.where(ok, torch.arange(L, device=dev)[None, :], torch.zeros_like(ok, dtype=torch.long)).max(1).values
    eta_u = eta0 * mult[pick]
    m = eta_u / eta0
    return eta_u[inv], {"eta_probes": int(U), "eta_mult_median": float(m.median()),
                        "eta_mult_min": float(m.min()), "eta_mult_max": float(m.max())}


def ladder_eta_block(blk, XATy, b0, ks, l1, l2, etas, yy, cfg):
    """Largest stable step on the active-set blocks (option active_set_block_step_size=
    "searched_on_active_set"; Section 3.3, Algorithm 5 and Section 4.4).

    The same ladder as ``ladder_eta`` but run on X_A from the inner loop's start b0, and anchored
    at the shared full-width step ``etas`` (rung 0), so the result is never below it. One probe
    per distinct (k, l2) (its first configuration's block) or per configuration, following
    ``step_size_share_search``. Returns per-configuration steps."""
    dev = b0.device
    C, s = b0.shape
    if cfg.eta_share == "k_l2":
        keys = torch.stack([ks.to(torch.float64), l2.to(torch.float64)], 1)
        uniq, inv = torch.unique(keys, dim=0, return_inverse=True)
        U = uniq.shape[0]
        first = torch.full((U,), C, device=dev, dtype=torch.long)
        first.scatter_reduce_(0, inv, torch.arange(C, device=dev), reduce="amin")
    else:
        U = C
        inv = first = torch.arange(C, device=dev)
    L = cfg.ladder_size
    mult = torch.tensor([cfg.ladder_ratio ** j for j in range(L)], device=dev, dtype=b0.dtype)
    rep = lambda t: t[first].repeat_interleave(L, dim=0)
    eta_r = (etas[first][:, None] * mult[None, :]).reshape(-1)
    k_r, l1_r, l2_r = rep(ks), rep(l1), rep(l2)
    M = blk.XA if blk.XA is not None else blk.GAA
    per_row = M.element_size() * (M.shape[1] * M.shape[2] + 6 * s)
    rows = max(1, cfg.mem_budget_bytes // per_row)
    obj = torch.empty(U * L, device=dev, dtype=b0.dtype)
    sub = blk.index(first)
    Msub = sub.XA if sub.XA is not None else sub.GAA
    for a in range(0, U * L, rows):
        idx = torch.arange(a, min(a + rows, U * L), device=dev)
        src = idx // L
        br = Block(XA=Msub[src]) if sub.XA is not None else Block(GAA=Msub[src])
        Xy = XATy[first][src]
        b = b0[first][src].clone()
        kmax = int(k_r[idx].max())
        for _ in range(cfg.probe_iters):
            b = hard_k(br.step(b, Xy, eta_r[idx], l1_r[idx], l2_r[idx], ridge=cfg.ss_ridge), k_r[idx], kmax)
        obj[idx] = yy + br.fval(b, Xy, l1_r[idx], l2_r[idx])
        del br, b
    obj = obj.view(U, L)
    ok = torch.isfinite(obj) & (obj <= obj[:, :1] * (1 + 1e-6))
    pick = torch.where(ok, torch.arange(L, device=dev)[None, :], torch.zeros_like(ok, dtype=torch.long)).max(1).values
    return (etas[first] * mult[pick])[inv], {"eta_block_mult_median": float(mult[pick].median())}
