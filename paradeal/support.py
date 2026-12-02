"""Support selection (Section 2.2.1, Algorithm 1) with the hard-soft thresholding update.

Each iteration is b <- H_k(soft(b - eta grad F_D(b), eta l1)). A configuration stops when r
consecutive updates have left its support unchanged (r = 1 is the paper's rule), or, with
``two_cycle``, when its support returns to the one two updates back. With
``support_return="best"`` the lowest-objective iterate seen is returned (Section 2.2.1,
"Returning the lowest-objective support"); the stopping rule is unchanged.
"""
from __future__ import annotations

import torch

from .ops import hard_k
from .shrinking import ShrinkingSchedule, shrink


def support_iht(step, P, b, cfg, cd: ShrinkingSchedule, fval=None, rec=None):
    """Support-selection sweeps (iterative hard thresholding) over the batch ``b`` (C, w).

    step(b, P) is the pre-threshold update; P holds per-row tensors (must include "ks").
    fval(b, P) is the objective up to a constant (needed for support_return="best").
    rec: optional trajectory Recorder; then P holds "rec_rows" (chunk rows), optionally
    "rec_cols" (block column -> feature) and "rec_mask" (rows that count). Recording only reads.
    Returns (b_out, iterations used, number of compactions)."""
    dev = b.device
    C = b.shape[0]
    out = torch.empty_like(b)
    idx = torch.arange(C, device=dev)
    S_old = b != 0
    S_older = torch.zeros_like(S_old)
    count = torch.zeros(C, dtype=torch.long, device=dev)
    running = torch.ones(C, dtype=torch.bool, device=dev)
    used = shrinks = 0
    best = cfg.support_return == "best" and fval is not None
    r = cfg.stop_r
    if best:
        b_best, f_best = b.clone(), fval(b, P)
        # a start with more than k nonzeros (dense user start, soft-thresholded active-set start)
        # is not feasible and never the returned iterate
        f_best = torch.where((b != 0).sum(1) > P["ks"], torch.full_like(f_best, float("inf")), f_best)
    for it in range(cfg.ss_max_iter):
        new = hard_k(step(b, P), P["ks"], int(P["ks"].max()))
        if rec is not None:
            m = running & P["rec_mask"] if "rec_mask" in P else running
            rec.push(P["rec_rows"], new, P.get("rec_cols"), m, fval(new, P))
        S_new = new != 0
        b = torch.where(running[:, None], new, b)
        used = it + 1
        same, cyc = (S_new == S_old).all(1), (S_new == S_older).all(1)
        if best:
            f = fval(b, P)
            better = running & (f < f_best)
            b_best = torch.where(better[:, None], b, b_best)
            f_best = torch.where(better, f, f_best)
        if r == 1:
            done = same | cyc if cfg.two_cycle else same
        else:
            count = torch.where(same, count + 1, torch.zeros_like(count))
            done = count >= r
            if cfg.two_cycle:
                done = done | (cyc & ~same)
        running = cd.stop(running, done)
        S_older, S_old = S_old, S_new
        n_run = int(running.sum())
        if n_run == 0:
            break
        if cd.should_shrink(n_run, running.numel()):
            if best:
                idx, b_best, (S_old, S_older, b, f_best, count), P, running = shrink(
                    running, idx, out, b_best, [S_old, S_older, b, f_best, count], P)
            else:
                idx, b, (S_old, S_older, count), P, running = shrink(
                    running, idx, out, b, [S_old, S_older, count], P)
            shrinks += 1
    out[idx] = b_best if best else b
    return out, used, shrinks


def select_full(design, ks, l1, l2, etas, cfg, cd, B0=None, rec=None, rec_rows=None):
    """Support selection at full width (no active set)."""
    C, p = ks.shape[0], design.p
    P = {"ks": ks, "etas": etas, "l1": l1, "l2": l2}
    if rec is not None:
        P["rec_rows"] = rec_rows
    step = lambda b, P: design.step(b, P["etas"], P["l1"], P["l2"], ridge=cfg.ss_ridge)
    fval = lambda b, P: design.fval(b, P["l1"], P["l2"])
    b0 = torch.zeros(C, p, device=design.device, dtype=design.dtype) if B0 is None else B0
    B, used, shrinks = support_iht(step, P, b0, cfg, cd, fval=fval, rec=rec)
    return B, {"iht_iters": used, "iht_shrinks": shrinks}
