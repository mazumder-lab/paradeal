"""Pair swaps (Section 3.4, Algorithm 7): local search after value modification.

Per round, for every configuration still running:
  1. correlations c = X^T (y - X b) (one full-width product for the batch);
  2. candidates: the M outside features with the largest single-feature gain g(c_j), and the
     D support features cheapest to drop;
  3. every move (add one, exchange one for one, add two, drop one add two, exchange two for
     two) is scored exactly with only the moved coefficients refit (Equations (23)-(25); a
     2x2 problem for two added features, closed form for l1 = 0,
     ``pair_swaps_coordinate_steps`` coordinate steps otherwise);
  4. the best move is applied if it lowers F by more than
     ``pair_swaps_min_relative_improvement`` * F; value modification then refits the new
     support (warm started) and the refit is kept if it lowers F further.
A configuration stops when no move helps, or after ``pair_swaps_max_rounds`` rounds.

The formulas assume every column of X has the same squared norm ``csq`` (1 for unit-norm
columns, as in the paper; n for unit-std columns).
"""
from __future__ import annotations

import torch

from .ops import soft
from .value_mod import value_modification


def _add_gain_1(c, l1, l2, csq):
    """Decrease of F from adding one feature with correlation c alone (Equation (23))."""
    return torch.clamp(2 * c.abs() - l1, min=0) ** 2 / (4 * (csq + l2))


def _add_value_1(c, l1, l2, csq):
    return torch.sign(c) * torch.clamp(2 * c.abs() - l1, min=0) / (2 * (csq + l2))


def _two_var(c1, c2, rho, l1, l2, csq, cd_steps):
    """min_u -2 u.c + a(u1^2 + u2^2) + 2 rho u1 u2 + l1(|u1| + |u2|), a = csq + l2.
    Returns (gain, u1, u2)."""
    a = csq + l2
    if bool((l1 == 0).all()):
        det = (a * a - rho * rho).clamp_min(1e-12)
        u1 = (a * c1 - rho * c2) / det
        u2 = (a * c2 - rho * c1) / det
    else:
        u1 = _add_value_1(c1, l1, l2, csq)
        u2 = torch.zeros_like(u1)
        for _ in range(cd_steps):
            u2 = soft(2 * c2 - 2 * rho * u1, l1) / (2 * a)
            u1 = soft(2 * c1 - 2 * rho * u2, l1) / (2 * a)
    f = -2 * (u1 * c1 + u2 * c2) + a * (u1 * u1 + u2 * u2) + 2 * rho * u1 * u2 + l1 * (u1.abs() + u2.abs())
    return -f, u1, u2


def round_moves(design, B, ks, l1, l2, cfg, csq):
    """Best move per configuration: (predicted dF, drop idx (C,2), add idx (C,2), add values (C,2));
    index -1 means unused."""
    dev = B.device
    C, p = B.shape
    c = design.corr(B)                                    # (C, p) correlations x_j^T r
    insup = B != 0
    nnz = insup.sum(1)
    room = ks - nnz
    l1c, l2c = l1[:, None], l2[:, None]
    g1 = _add_gain_1(c, l1c, l2c, csq).masked_fill(insup, -1.0)
    M = min(cfg.ps_add, p)
    gJ, J = g1.topk(M, dim=1)
    cJ = c.gather(1, J)
    validJ = gJ >= 0
    k_max = max(int(nnz.max()), 1)
    S = B.abs().topk(k_max, dim=1).indices                # support first, then padding
    smask = torch.arange(k_max, device=dev)[None, :] < nnz[:, None]
    bS = B.gather(1, S) * smask
    cS = c.gather(1, S)
    cost = (2 * bS * cS + csq * bS * bS - l1c * bS.abs() - l2c * bS * bS)
    cost = cost.masked_fill(~smask, float("inf"))         # increase of F when dropping alone
    GJS = design.cross(J, S, smask)                       # (C, M, k_max)
    GJJ = design.cross(J, J)                              # (C, M, M)

    best = torch.zeros(C, device=dev, dtype=B.dtype)
    drop = torch.full((C, 2), -1, dtype=torch.long, device=dev)
    add = torch.full((C, 2), -1, dtype=torch.long, device=dev)
    val = torch.zeros(C, 2, device=dev, dtype=B.dtype)
    ar = torch.arange(C, device=dev)

    def take(dF, d0, d1, a0, a1, v0, v1):
        nonlocal best
        better = dF < best
        best = torch.where(better, dF, best)
        for t, newv in ((drop[:, 0], d0), (drop[:, 1], d1), (add[:, 0], a0), (add[:, 1], a1)):
            t.copy_(torch.where(better, newv, t))
        val[:, 0] = torch.where(better, v0, val[:, 0])
        val[:, 1] = torch.where(better, v1, val[:, 1])

    neg1 = torch.full((C,), -1, dtype=torch.long, device=dev)
    zero = torch.zeros(C, device=dev, dtype=B.dtype)
    moves = cfg.ps_moves
    if moves in ("single", "pair"):
        dF = torch.where((room >= 1) & validJ[:, 0], -gJ[:, 0], zero)          # add one
        take(dF, neg1, neg1, J[:, 0], neg1, _add_value_1(cJ[:, 0], l1, l2, csq), zero)
        cp = cJ[:, :, None] + bS[:, None, :] * GJS                           # exchange one for one
        gain = _add_gain_1(cp, l1[:, None, None], l2[:, None, None], csq)
        dF = cost[:, None, :] - gain
        dF = dF.masked_fill(~validJ[:, :, None], float("inf"))
        flat = dF.reshape(C, -1)
        v, ix = flat.min(1)
        jm, im = ix // k_max, ix % k_max
        cbest = cp.reshape(C, -1).gather(1, ix[:, None]).squeeze(1)
        take(torch.where(torch.isfinite(v), v, zero), S[ar, im], neg1, J[ar, jm], neg1,
             _add_value_1(cbest, l1, l2, csq), zero)
        del cp, gain, dF, flat
    if moves in ("pair", "paironly"):
        ia, ib = torch.triu_indices(M, M, 1, device=dev)                     # add pairs
        rho = GJJ[:, ia, ib]
        okA = validJ[:, ia] & validJ[:, ib]
        Dn = min(cfg.ps_drop, k_max)
        cD, Dpos = cost.topk(Dn, dim=1, largest=False)                       # cheapest to drop alone
        okD = torch.isfinite(cD)
        bD = bS.gather(1, Dpos)
        cSD = cS.gather(1, Dpos)
        GJD = GJS.gather(2, Dpos[:, None, :].expand(-1, M, -1))              # (C, M, Dn)
        Dind = S.gather(1, Dpos)
        GDD = design.cross(Dind, Dind)
        L1, L2 = l1[:, None], l2[:, None]
        steps = cfg.ps_cd_steps
        # add two
        g, u1, u2 = _two_var(cJ[:, ia], cJ[:, ib], rho, L1, L2, csq, steps)
        dF = torch.where(okA, -g, torch.full_like(g, float("inf")))
        v, ix = dF.min(1)
        ok = (room >= 2) & torch.isfinite(v)
        take(torch.where(ok, v, zero), neg1, neg1, J[ar, ia[ix]], J[ar, ib[ix]], u1[ar, ix], u2[ar, ix])
        # drop one (of the D candidates), add two
        c1 = cJ[:, ia][:, :, None] + GJD[:, ia, :] * bD[:, None, :]
        c2 = cJ[:, ib][:, :, None] + GJD[:, ib, :] * bD[:, None, :]
        g, u1, u2 = _two_var(c1, c2, rho[:, :, None], L1[:, :, None], L2[:, :, None], csq, steps)
        dF = cD[:, None, :] - g
        dF = dF.masked_fill(~(okA[:, :, None] & okD[:, None, :]), float("inf"))
        v, ix = dF.reshape(C, -1).min(1)
        pi, di = ix // Dn, ix % Dn
        ok = (room >= 1) & torch.isfinite(v)
        take(torch.where(ok, v, zero), S[ar, Dpos[ar, di]], neg1, J[ar, ia[pi]], J[ar, ib[pi]],
             u1.reshape(C, -1)[ar, ix], u2.reshape(C, -1)[ar, ix])
        # exchange two for two
        if Dn >= 2:
            da, db = torch.triu_indices(Dn, Dn, 1, device=dev)
            bda, bdb = bD[:, da], bD[:, db]
            dcost = (2 * (bda * cSD[:, da] + bdb * cSD[:, db]) + csq * (bda * bda) + csq * (bdb * bdb)
                     + 2 * bda * bdb * GDD[:, da, db]
                     - L1 * (bda.abs() + bdb.abs()) - L2 * (bda * bda + bdb * bdb))
            okQ = okD[:, da] & okD[:, db]
            cq = cJ[:, :, None] + GJD[:, :, da] * bda[:, None, :] + GJD[:, :, db] * bdb[:, None, :]
            c1, c2 = cq[:, ia, :], cq[:, ib, :]
            g, u1, u2 = _two_var(c1, c2, rho[:, :, None], L1[:, :, None], L2[:, :, None], csq, steps)
            dF = dcost[:, None, :] - g
            dF = dF.masked_fill(~(okA[:, :, None] & okQ[:, None, :]), float("inf"))
            Q = da.numel()
            v, ix = dF.reshape(C, -1).min(1)
            pi, qi = ix // Q, ix % Q
            ok = torch.isfinite(v)
            take(torch.where(ok, v, zero), S[ar, Dpos[ar, da[qi]]], S[ar, Dpos[ar, db[qi]]],
                 J[ar, ia[pi]], J[ar, ib[pi]], u1.reshape(C, -1)[ar, ix], u2.reshape(C, -1)[ar, ix])
    return best, drop, add, val


def _apply_move(B, drop, add, val, rows):
    Bn = B[rows].clone()
    r = torch.arange(rows.numel(), device=B.device)
    for t in range(2):
        d = drop[rows, t]
        m = d >= 0
        Bn[r[m], d[m]] = 0.0
    for t in range(2):
        a = add[rows, t]
        m = a >= 0
        Bn[r[m], a[m]] = val[rows, t][m]
    return Bn


def pair_swaps(design, B, ks, l1, l2, cfg, cd, csq, sig2=None):
    """Run pair swaps on B (C, p) in place. Returns (B, info)."""
    dev = B.device
    C = B.shape[0]
    F = design.objective(B, l1, l2)
    F0 = F.clone()
    running = torch.ones(C, dtype=torch.bool, device=dev)
    nmoves = torch.zeros(C, dtype=torch.long, device=dev)
    rounds = 0
    for _ in range(cfg.ps_max_rounds):
        idx = running.nonzero().squeeze(1)
        if idx.numel() == 0:
            break
        rounds += 1
        dF, drop, add, val = round_moves(design, B[idx], ks[idx], l1[idx], l2[idx], cfg, csq)
        improve = dF < -cfg.ps_rel_eps * F[idx]
        running[idx[~improve]] = False
        mv = idx[improve]
        if mv.numel():
            sub = improve.nonzero().squeeze(1)
            Bm = _apply_move(B[idx], drop, add, val, sub)
            Fm = design.objective(Bm, l1[mv], l2[mv])
            Bv, _ = value_modification(design, Bm, ks[mv], l1[mv], l2[mv], cfg, cd, sig2=sig2)
            Fv = design.objective(Bv, l1[mv], l2[mv])
            use_v = (Fv < Fm)[:, None]
            Bnew = torch.where(use_v, Bv, Bm)
            Fnew = torch.minimum(Fv, Fm)
            ok = Fnew < F[mv]                     # never accept a worse point
            B[mv[ok]] = Bnew[ok]
            F[mv[ok]] = Fnew[ok]
            nmoves[mv[ok]] += 1
            running[mv[~ok]] = False
    return B, {"ps_rounds": rounds, "ps_moves_mean": float(nmoves.float().mean()) if C else 0.0,
               "ps_moves_max": int(nmoves.max()) if C else 0, "ps_still_improving": int(running.sum()),
               "ps_F_before": F0, "ps_F_after": F}
