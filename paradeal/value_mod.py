"""Value modification (Section 2.2.2) and the Computation-Memory Tradeoff Problem
(Section 2.6).

On the support S found by support selection, solve the convex problem
    min ||y - X b||^2 + l1 ||b||_1 + l2 ||b||^2   s.t.  b_j = 0 for j not in S.
l1 = 0: conjugate gradients on (X_S^T X_S + l2 I) b = X_S^T y (Algorithm 2; with standardized
columns the Jacobi preconditioner is a constant multiple of I, so preconditioned and plain
conjugate gradients take the same steps).
l1 > 0: proximal gradient restricted to S, step value_modification_step_fraction /
(sigma_max^2 + l2). Both stop a configuration at the relative tolerance
``value_modification_tolerance``.

Three ways to batch configurations whose supports differ (option ``memory_strategy``,
Section 2.6):
* "resize_to_candidate_set"  Resizing to Candidate Set: gather each configuration's (n x k_max)
                             block, padded columns masked (the Section 5 configuration);
* "maintain_length_p"        Maintaining Length p: length-p vectors, projection by a (C x p)
                             overlay;
* "union"                    Union Method: restrict X to the union of the supports, then as
                             "maintain_length_p".
"""
from __future__ import annotations

import torch

from .shrinking import ShrinkingSchedule, shrink


def _cg(matvec, P, x, rhs, cfg, cd: ShrinkingSchedule):
    """Batched conjugate gradients with the configured shrinking strategy; a row stops at ||r|| <= tol ||rhs||."""
    dev = x.device
    r = rhs - matvec(x, P)
    pdir = r.clone()
    rr = (r * r).sum(1)
    rhs_n = rhs.norm(dim=1).clamp_min(1e-30)
    out = torch.empty_like(x)
    idx = torch.arange(x.shape[0], device=dev)
    running = rr.sqrt() > cfg.vm_tol * rhs_n
    if not cd.early_stop:
        running = torch.ones_like(running)
    shrinks = it = 0
    for it in range(cfg.cg_max_iter):
        n_run = int(running.sum())
        if n_run == 0:
            break
        if cd.should_shrink(n_run, running.numel()):
            idx, x, (r, pdir, rr, rhs_n), P, running = shrink(running, idx, out, x, [r, pdir, rr, rhs_n], P)
            shrinks += 1
        Ap = matvec(pdir, P)
        alpha = torch.where(running, rr / (pdir * Ap).sum(1).clamp_min(1e-30), torch.zeros_like(rr))
        x = x + alpha[:, None] * pdir
        r = r - alpha[:, None] * Ap
        rr_new = (r * r).sum(1)
        pdir = r + (rr_new / rr.clamp_min(1e-30))[:, None] * pdir
        rr = rr_new
        running = cd.stop(running, ~(rr.sqrt() > cfg.vm_tol * rhs_n))
    out[idx] = x
    return out, {"cg_iters": it, "cg_shrinks": shrinks}


def _pg(step, P, x, cfg, cd: ShrinkingSchedule):
    """Batched proximal gradient with the configured shrinking strategy; a row stops when
    ||b_new - b|| <= tol ||b_new||. step(x, P) must already apply the support mask."""
    out = torch.empty_like(x)
    idx = torch.arange(x.shape[0], device=x.device)
    running = torch.ones(x.shape[0], dtype=torch.bool, device=x.device)
    shrinks = it = 0
    for it in range(cfg.vm_max_iter):
        new = step(x, P)
        done = (new - x).norm(dim=1) <= cfg.vm_tol * new.norm(dim=1).clamp_min(1e-12)
        x = torch.where(running[:, None], new, x)
        running = cd.stop(running, done)
        n_run = int(running.sum())
        if n_run == 0:
            break
        if cd.should_shrink(n_run, running.numel()):
            idx, x, _, P, running = shrink(running, idx, out, x, [], P)
            shrinks += 1
    out[idx] = x
    return out, {"vm_iters": it + 1, "vm_shrinks": shrinks}


def _masked_sigma2(design, O, iters, margin, seed):
    """sigma_max^2 of X restricted to each row's overlay O (C, w), by masked power iteration."""
    g = torch.Generator(device=design.device).manual_seed(seed)
    v = torch.randn(O.shape, device=design.device, generator=g, dtype=design.dtype) * O
    v /= v.norm(dim=1, keepdim=True).clamp_min(1e-30)
    for _ in range(iters):
        w = O * design.xtx(v)
        v = w / w.norm(dim=1, keepdim=True).clamp_min(1e-30)
    return design.xb_sq(v) * margin


def _split(l1, cfg):
    if cfg.vm_solver == "auto":
        return l1 == 0
    if cfg.vm_solver == "cg":
        return torch.ones_like(l1, dtype=torch.bool)
    return torch.zeros_like(l1, dtype=torch.bool)


def value_modification(design, B, ks, l1, l2, cfg, cd: ShrinkingSchedule, sig2=None, vm_scale=1.0, support=None):
    """Refit every row of B (C, p) on its support. Returns (B_refit, info).

    The support of a row is its nonzeros, or the boolean (C, p) ``support`` when given (used by
    ``paradeal.refit``, where starting values may be zero on the support)."""
    if cfg.cmtp == "resize":
        return _vm_resize(design, B, ks, l1, l2, cfg, cd, sig2, vm_scale, support)
    if cfg.cmtp == "maintain_p":
        return _vm_overlay(design, B, l1, l2, cfg, cd, sig2, vm_scale, support)
    # union
    U = ((B != 0) if support is None else support).any(0).nonzero().squeeze(1)
    if U.numel() == 0:
        return torch.zeros_like(B), {"union_width": 0}
    dU = design.restrict(U)
    bU, info = _vm_overlay(dU, B[:, U].contiguous(), l1, l2, cfg, cd, sig2, vm_scale,
                           None if support is None else support[:, U].contiguous())
    res = torch.zeros_like(B)
    res[:, U] = bU
    info["union_width"] = int(U.numel())
    return res, info


def _vm_resize(design, B, ks, l1, l2, cfg, cd, sig2, vm_scale, support=None):
    C = B.shape[0]
    k_max = max(1, int(ks.max()))
    if support is None:
        S = B.abs().topk(k_max, dim=1).indices                     # support first, then padding
        mask = torch.arange(k_max, device=B.device)[None, :] < (B != 0).sum(1, keepdim=True)
    else:
        key = torch.where(support, B.abs(), torch.full_like(B, -1.0))
        S = key.topk(k_max, dim=1).indices
        mask = torch.arange(k_max, device=B.device)[None, :] < support.sum(1, keepdim=True)
    XS = design.block(S, mask)                                    # (C, n, k_max), padded cols 0
    if design.gram:
        XSTy = design.XTy1.expand(C, -1).gather(1, S) * mask
    else:
        XSTy = XS.xty(design.y)
    b = B.gather(1, S) * mask
    ridge = _split(l1, cfg)
    info = {}
    # one (C, n, k_max) block in memory: no copy when one solver takes every row, and the full
    # block is released once it has been split between the two solvers
    n_ridge = int(ridge.sum())
    if n_ridge in (0, C):
        XS_r = XS_l = XS
    else:
        XS_r, XS_l = XS.index(ridge.nonzero().squeeze(1)), XS.index((~ridge).nonzero().squeeze(1))
    del XS
    if n_ridge:
        rows = ridge.nonzero().squeeze(1)
        P = {"XS": XS_r, "l2": l2[rows]}
        del XS_r
        A = lambda v, P: P["XS"].gram_mv(v) + P["l2"][:, None] * v
        out, inf = _cg(A, P, b[rows].clone(), XSTy[rows], cfg, cd)
        b[rows] = out * mask[rows]
        info.update(inf)
    lasso = ~ridge
    if n_ridge < C:
        rows = lasso.nonzero().squeeze(1)
        P = {"XS": XS_l, "XSTy": XSTy[rows], "l1": l1[rows], "l2": l2[rows], "mask": mask[rows]}
        del XS_l
        if cfg.vm_step == "restricted":
            s2 = P["XS"].sigma2(cfg.block_power_iters, cfg.block_power_margin, cfg.seed)
        else:
            s2 = torch.full_like(P["l2"], float(sig2))
        P["etas"] = cfg.vm_eta_fraction * vm_scale / (s2 + P["l2"])
        step = lambda x, P: P["XS"].step(x, P["XSTy"], P["etas"], P["l1"], P["l2"]) * P["mask"]
        out, inf = _pg(step, P, b[rows], cfg, cd)
        b[rows] = out
        info.update(inf)
    res = torch.zeros_like(B)
    res.scatter_(1, S, b)
    return res, info


def _vm_overlay(design, B, l1, l2, cfg, cd, sig2, vm_scale, support=None):
    """Maintaining Length p (on the full design, or on the union design)."""
    O = (B != 0) if support is None else support                   # boolean overlay
    b = B * O
    ridge = _split(l1, cfg)
    info = {}
    if bool(ridge.any()):
        rows = ridge.nonzero().squeeze(1)
        P = {"O": O[rows], "l2": l2[rows]}
        A = lambda v, P: P["O"] * design.xtx(v) + P["l2"][:, None] * v
        rhs = O[rows] * design.XTy1
        out, inf = _cg(A, P, b[rows].clone(), rhs, cfg, cd)
        b[rows] = out * O[rows]
        info.update(inf)
    lasso = ~ridge
    if bool(lasso.any()):
        rows = lasso.nonzero().squeeze(1)
        P = {"O": O[rows], "l1": l1[rows], "l2": l2[rows]}
        if cfg.vm_step == "restricted":
            s2 = _masked_sigma2(design, P["O"], cfg.block_power_iters, cfg.block_power_margin, cfg.seed)
        else:
            s2 = torch.full_like(P["l2"], float(sig2))
        P["etas"] = cfg.vm_eta_fraction * vm_scale / (s2 + P["l2"])
        step = lambda x, P: design.step(x, P["etas"], P["l1"], P["l2"]).mul_(P["O"])
        out, inf = _pg(step, P, b[rows], cfg, cd)
        b[rows] = out
        info.update(inf)
    return b, info
