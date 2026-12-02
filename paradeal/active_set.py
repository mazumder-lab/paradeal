"""Active set support selection (Section 2.7, Algorithm 5).

Support selection runs on a block X_A of |A| columns per configuration; after each inner
sweep one full-width hard-soft thresholding update checks whether the support changes. If
it does, A becomes the |A| largest entries of that full-width update and another round
starts; a configuration also stops when its active set repeats or two-cycles. The searched
eta serves both the full-width and the block steps, since both iterate on k-sparse vectors.

|A| is shared by the batch (Appendix I, "Parallelizing the Active Set Across k"):
``active_set_size`` gives max(active_set_min_size, active_set_size_multiplier * k_max), or
``active_set_fixed_size`` when it is set.
"""
from __future__ import annotations

import torch

from .ops import hard_k
from .shrinking import ShrinkingSchedule, shrink
from .stepsize import ladder_eta_block
from .support import support_iht


def active_set_size(cfg, k_max, p):
    s = cfg.as_size if cfg.as_size is not None else max(cfg.as_min_size, cfg.as_mult * int(k_max))
    return int(min(s, p))


def select_active_set(design, ks, l1, l2, etas, s, cfg, cd: ShrinkingSchedule, B0=None, rec=None, rec_rows=None):
    dev, C, p = design.device, ks.shape[0], design.p
    XTy1 = design.XTy1
    out = torch.empty(C, p, device=dev, dtype=design.dtype)
    idx = torch.arange(C, device=dev)
    P = {"ks": ks, "etas": etas, "l1": l1, "l2": l2}
    if rec is not None:                                   # trajectory recording (read-only)
        P["rec_rows"] = rec_rows
    fstep = lambda B, P: design.step(B, P["etas"], P["l1"], P["l2"], ridge=cfg.ss_ridge)
    step = lambda b, Q: Q["XA"].step(b, Q["XATy"], Q["etas"], Q["l1"], Q["l2"], ridge=cfg.ss_ridge)
    fval = lambda b, Q: Q["XA"].fval(b, Q["XATy"], Q["l1"], Q["l2"])
    V = fstep(torch.zeros(C, p, device=dev, dtype=design.dtype) if B0 is None else B0, P)
    B_w = hard_k(V, ks, int(ks.max()))
    if rec is not None:
        rec.push(rec_rows, B_w, None, torch.ones(C, dtype=torch.bool, device=dev), design.fval(B_w, l1, l2))
    best = cfg.support_return == "best"
    if best:
        B_best, F_best = B_w.clone(), design.fval(B_w, l1, l2)
    A_w = V.abs().topk(s, dim=1).indices.sort(dim=1).values
    # Algorithm 5 variant: the first inner sweep starts from the update before H_k
    start1 = V.gather(1, A_w) if cfg.as_soft_start else None
    block_info = {}
    A_o = torch.full_like(A_w, -1)
    A_older = torch.full_like(A_w, -2)
    running = torch.ones(C, dtype=torch.bool, device=dev)
    rounds = inner = shrinks = inner_shrinks = 0
    for _ in range(cfg.as_max_rounds):
        running = running & ~((A_w == A_o).all(1) | (A_w == A_older).all(1))
        if not bool(running.any()):
            break
        rounds += 1
        Q = dict(P)
        Q["XA"] = design.block(A_w, contiguous=True)                 # (C', n, s)
        Q["XATy"] = XTy1.expand(A_w.shape[0], -1).gather(1, A_w)
        if rec is not None:
            Q["rec_mask"], Q["rec_cols"] = running, A_w
        b_start = start1 if (rounds == 1 and start1 is not None) else B_w.gather(1, A_w)
        if cfg.as_block_eta:                      # a second searched step for the X_A sweeps
            if rounds == 1:
                P["etas_A"], block_info = ladder_eta_block(Q["XA"], Q["XATy"], b_start, P["ks"], P["l1"],
                                                           P["l2"], P["etas"], design.yy, cfg)
            Q["etas"] = P["etas_A"]
        start1 = None
        bA, used, sh = support_iht(step, Q, b_start, cfg, cd, fval=fval, rec=rec)
        del Q
        inner += used
        inner_shrinks += sh
        B_o = torch.zeros(A_w.shape[0], p, device=dev, dtype=design.dtype)
        B_o.scatter_(1, A_w, bA)
        V = fstep(B_o, P)
        B_new = hard_k(V, P["ks"], int(P["ks"].max()))
        if rec is not None:
            rec.push(P["rec_rows"], B_new, None, running, design.fval(B_new, P["l1"], P["l2"]))
        if best:
            for Bc in (B_o, B_new):
                Fc = design.fval(Bc, P["l1"], P["l2"])
                better = running & (Fc < F_best)
                B_best = torch.where(better[:, None], Bc, B_best)
                F_best = torch.where(better, Fc, F_best)
        stopped = ((B_new != 0) == (B_o != 0)).all(1)
        B_w = torch.where(running[:, None], B_new, B_w)
        running = running & ~stopped
        n_run = int(running.sum())
        if n_run == 0:
            break
        A_older, A_o = A_o, A_w
        A_w = torch.where(running[:, None], V.abs().topk(s, dim=1).indices.sort(dim=1).values, A_w)
        del V, B_new, B_o
        if cd.should_shrink(n_run, running.numel()):
            if best:
                idx, B_best, (A_w, A_o, A_older, B_w, F_best), P, running = shrink(
                    running, idx, out, B_best, [A_w, A_o, A_older, B_w, F_best], P)
            else:
                idx, B_w, (A_w, A_o, A_older), P, running = shrink(running, idx, out, B_w,
                                                                   [A_w, A_o, A_older], P)
            shrinks += 1
    out[idx] = B_best if best else B_w
    return out, {"as_rounds": rounds, "iht_iters_total": inner, "as_shrinks": shrinks,
                 "iht_shrinks": inner_shrinks, "s": s, **block_info}
