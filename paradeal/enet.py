"""The L1+L2 mode (elastic net, no hard thresholding; Appendix L, "Experimental Setup in Detail").

``enet_full``: proximal gradient or FISTA at full width over all configurations, with Dynamic
Shrinking; a configuration stops when its relative change falls below
``elastic_net_tolerance``.
Plain proximal gradient uses 0.9 of the stability limit 2/L; FISTA uses 1/L, with
L = 2 (sigma_max^2(X) + l2). Optional adaptive restart (O'Donoghue and Candes, 2015).

``enet_working_set``: the working-set variant that was tested and not adopted. Each
configuration starts from the (at most ``elastic_net_working_set_size``) features violating optimality at
beta = 0, solves on its block, then checks |grad_j| <= l1 (1 + margin) at full width and adds
the violators, until none remain (which certifies the full solution).
"""
from __future__ import annotations

import math

import torch

from .shrinking import ShrinkingSchedule, shrink


def enet_full(design, l1, l2, sig2, cfg, cd: ShrinkingSchedule, B0=None, etas=None):
    dev, C, p = design.device, l1.shape[0], design.p
    accel = cfg.enet_accel
    if etas is None:
        etas = (0.5 if accel else 0.9) / (sig2 + l2)
    P = {"etas": etas, "l1": l1, "l2": l2}
    out = torch.empty(C, p, device=dev, dtype=design.dtype)
    idx = torch.arange(C, device=dev)
    B = torch.zeros(C, p, device=dev, dtype=design.dtype) if B0 is None else B0
    Z = B
    t = torch.ones(C, device=dev, dtype=design.dtype)     # per-configuration momentum counter
    running = torch.ones(C, dtype=torch.bool, device=dev)
    shrinks = it = restarts = 0
    for it in range(cfg.enet_max_iter):
        new = design.step(Z, P["etas"], P["l1"], P["l2"])
        new = torch.where(running[:, None], new, B)
        done = (new - B).norm(dim=1) <= cfg.enet_tol * new.norm(dim=1).clamp_min(1e-12)
        if accel:
            if cfg.enet_restart:
                up = ((Z - new) * (new - B)).sum(1) > 0
                restarts += int(up.sum())
                t = torch.where(up, torch.ones_like(t), t)
            t_new = (1 + torch.sqrt(1 + 4 * t * t)) / 2
            Z = torch.where(running[:, None], new + ((t - 1) / t_new)[:, None] * (new - B), new)
            t = t_new
        else:
            Z = new
        B = new
        running = cd.stop(running, done)
        n_run = int(running.sum())
        if n_run == 0:
            break
        if cd.should_shrink(n_run, running.numel()):
            idx, B, (Z, t), P, running = shrink(running, idx, out, B, [Z, t], P)
            shrinks += 1
    out[idx] = B
    return out, {"pgd_iters": it + 1, "unconverged": int(running.sum()), "shrinks": shrinks,
                 "restarts": restarts}


def _restricted_solve(blk, XATy, b, mask, P, accel, cfg, cd):
    C = b.shape[0]
    out = torch.empty_like(b)
    idx = torch.arange(C, device=b.device)
    P = dict(P, XA=blk, XATy=XATy, mask=mask)
    Z, t = b, 1.0
    running = torch.ones(C, dtype=torch.bool, device=b.device)
    it = 0
    for it in range(cfg.enet_max_iter):
        new = P["XA"].step(Z, P["XATy"], P["etas"], P["l1"], P["l2"]) * P["mask"]
        new = torch.where(running[:, None], new, b)
        done = (new - b).norm(dim=1) <= cfg.enet_tol * new.norm(dim=1).clamp_min(1e-12)
        if accel:
            t_new = (1 + math.sqrt(1 + 4 * t * t)) / 2
            Z = torch.where(running[:, None], new + ((t - 1) / t_new) * (new - b), new)
            t = t_new
        else:
            Z = new
        b = new
        running = cd.stop(running, done)
        n_run = int(running.sum())
        if n_run == 0:
            break
        if cd.should_shrink(n_run, running.numel()):
            idx, b, (Z,), P, running = shrink(running, idx, out, b, [Z], P)
    out[idx] = b
    return out, it + 1


def _repack(A, mask, b):
    """Move each row's valid working-set columns to the front and trim the shared width."""
    order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)
    A, mask, b = A.gather(1, order), mask.gather(1, order), b.gather(1, order)
    w = max(1, int(mask.sum(1).max()))
    return A[:, :w], mask[:, :w], b[:, :w]


def enet_working_set(design, l1, l2, cfg, cd: ShrinkingSchedule):
    dev, C, p = design.device, l1.shape[0], design.p
    XTy1 = design.XTy1
    accel = cfg.enet_accel
    frac = 0.5 if accel else 0.9
    S0 = cfg.enet_as_size
    out = torch.zeros(C, p, device=dev, dtype=design.dtype)
    idx = torch.arange(C, device=dev)
    P = {"l1": l1, "l2": l2}
    viol = (2.0 * XTy1.abs()) - l1[:, None]                          # (C, p), beta = 0
    m = (viol > 0).sum(1).clamp(max=S0)
    live = m > 0                                                     # others: beta = 0 is optimal
    idx, viol, m, P = idx[live], viol[live], m[live], {k: v[live] for k, v in P.items()}
    w = max(1, int(m.max())) if idx.numel() else 1
    A = viol.topk(w, dim=1).indices if idx.numel() else torch.zeros(0, 1, dtype=torch.long, device=dev)
    mask = torch.arange(w, device=dev)[None, :] < m[:, None]
    b = torch.zeros(A.shape[0], w, device=dev, dtype=design.dtype)
    del viol
    rounds = inner = 0
    for _ in range(cfg.enet_as_max_rounds):
        if idx.numel() == 0:
            break
        rounds += 1
        blk = design.block(A, mask)
        XATy = XTy1.expand(A.shape[0], -1).gather(1, A) * mask
        P["etas"] = frac / (blk.sigma2(cfg.block_power_iters, cfg.block_power_margin, cfg.seed) + P["l2"])
        b, used = _restricted_solve(blk, XATy, b, mask, P, accel, cfg, cd)
        inner += used
        del blk, XATy
        Bf = torch.zeros(A.shape[0], p, device=dev, dtype=design.dtype)
        Bf.scatter_(1, A, b * mask)
        g = design.grad(Bf, P["l2"])
        inA = torch.zeros(A.shape[0], p, dtype=torch.bool, device=dev)
        inA.scatter_(1, A, mask)
        viol = (g.abs() - P["l1"][:, None] * (1 + cfg.enet_kkt_margin)).masked_fill(inA, -float("inf"))
        del g, inA
        nv = (viol > 0).sum(1)
        done = nv == 0
        out[idx[done]] = Bf[done]
        del Bf
        keep = ~done
        if not bool(keep.any()):
            idx = idx[keep]
            break
        idx, A, mask, b, viol, nv = idx[keep], A[keep], mask[keep], b[keep], viol[keep], nv[keep]
        P = {k: v[keep] for k, v in P.items()}
        if cfg.enet_as_growth == "5x":
            cap = torch.clamp(5 * (b != 0).sum(1), min=S0)
        else:
            cap = torch.full_like(nv, S0)
        take = torch.minimum(nv, cap)
        add = int(take.max())
        A = torch.cat([A, viol.topk(add, dim=1).indices], 1)
        mask = torch.cat([mask, torch.arange(add, device=dev)[None, :] < take[:, None]], 1)
        b = torch.cat([b, torch.zeros(b.shape[0], add, device=dev, dtype=design.dtype)], 1)
        A, mask, b = _repack(A, mask, b)
        del viol
    unfinished = int(idx.numel()) if rounds == cfg.enet_as_max_rounds else 0
    if idx.numel() and rounds == cfg.enet_as_max_rounds:            # round cap: keep last iterate
        Bf = torch.zeros(A.shape[0], p, device=dev, dtype=design.dtype)
        Bf.scatter_(1, A, b * mask)
        out[idx] = Bf
    return out, {"as_rounds": rounds, "restricted_iters_total": inner, "as_unfinished": unfinished}
