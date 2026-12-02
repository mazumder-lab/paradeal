"""The ParaDeAl driver: ``fit`` solves every configuration of a grid or tuple list at once.

L0 modes (L0L1, L0L2, L0L1L2), per chunk of configurations:
  1. step sizes (Section 3.3): ladder search per distinct (k, l2), or a fixed fraction;
  2. support selection (Section 2.2.1), inside the active set procedure (Section 2.7) or at
     full width;
  3. value modification on the support (Section 2.2.2) with the chosen memory strategy
     (``memory_strategy``, Section 2.6);
  4. divergence guard: a configuration ending above F(0) = ||y||^2 (or non-finite) is
     re-solved with eta / 2^t and the value-modification step / 2^t, t = 1, ...,
     divergence_guard_max_retries;
  5. optional Karush-Kuhn-Tucker (KKT) optimality refinement (experimental, off);
  6. pair swaps (Section 3.4), as a separate pass over all configurations after the chunks.
L1L2 mode: proximal gradient or FISTA at full width (or the working-set variant).

Configurations are sorted by k (similar k share a chunk), processed in chunks sized to the
memory budget, and returned in the order they were given. Every loop uses the configured
shrinking strategy (``shrinking``; Dynamic Shrinking by default).
"""
from __future__ import annotations

import contextlib
import math
import time

import numpy as np
import torch

from .active_set import active_set_size, select_active_set
from .config import L0_MODES, ParaDeAlConfig, normalize_mode
from .data import column_sq_norm
from .enet import enet_full, enet_working_set
from .grid import ConfigSet, as_configset, grid
from .kkt import kkt_refine
from .ops import Design, sigma2_full
from .pair_swap import pair_swaps
from .result import Result, SparseCoef
from .shrinking import ShrinkingSchedule
from .stepsize import fraction_eta, ladder_eta
from .support import select_full
from .trajectory import Recorder
from .value_mod import value_modification

_DT = {"float32": torch.float32, "float64": torch.float64}


# ---------------------------------------------------------------------------- helpers

def _device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(name)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"device={name!r} requested but CUDA is not available")
    return dev


def _sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


@contextlib.contextmanager
def _tf32(allow):
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = allow
    torch.backends.cudnn.allow_tf32 = allow
    try:
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def _to_tensor(a, dev, dtype):
    if isinstance(a, torch.Tensor):
        return a.to(device=dev, dtype=dtype)
    return torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)


def _check_standardized_torch(XT, scale, tol, block=4096):
    """The check of data.check_standardized, column blocks in float64 on the device."""
    p, n = XT.shape
    worst_mean = worst_dev = 0.0
    for a in range(0, p, block):
        Xb = XT[a:a + block].double()
        worst_mean = max(worst_mean, float(Xb.mean(1).abs().max()))
        nrm = Xb.pow(2).sum(1).sqrt()
        if scale == "unit_std":
            nrm = nrm / math.sqrt(n)
        live = nrm > 0
        if bool(live.any()):
            worst_dev = max(worst_dev, float((nrm[live] - 1).abs().max()))
    if worst_mean >= tol or worst_dev >= tol:
        what = "L2 norm 1" if scale == "unit_norm" else "standard deviation 1"
        raise ValueError(f"X is not standardized: max |column mean| = {worst_mean:.3g}, max |scale - 1| = "
                         f"{worst_dev:.3g} (need mean 0 and {what} within {tol}). Use "
                         f"paradeal.standardize(X, scale={scale!r}), or pass standardization='none' to skip "
                         f"this check (pair swaps then need equal column norms).")


def _infer_mode(cs: ConfigSet):
    if np.all(cs.k == 0):
        return "L1L2"
    if np.all(cs.lambda1 == 0):
        return "L0L2"
    if np.all(cs.lambda2 == 0):
        return "L0L1"
    return "L0L1L2"


def _validate(cs: ConfigSet, mode, c, inits, p):
    if len(cs) == 0:
        raise ValueError("no configurations given")
    if mode in L0_MODES:
        if np.any(cs.k < 1):
            raise ValueError(f"mode {mode} needs k >= 1 for every configuration (k = 0 means no cardinality "
                             "constraint, which is mode 'L1L2')")
        if np.any(cs.k > p):
            raise ValueError(f"k = {int(cs.k.max())} exceeds the number of features p = {p}")
        if mode == "L0L1" and np.any(cs.lambda2 != 0):
            raise ValueError("mode L0L1 needs lambda2 = 0; use mode 'L0L1L2' for both penalties")
        if mode == "L0L2" and np.any(cs.lambda1 != 0):
            raise ValueError("mode L0L2 needs lambda1 = 0; use mode 'L0L1L2' for both penalties")
    if mode == "L1L2" and np.any(cs.k > 0):
        raise ValueError("mode L1L2 (the elastic net) has no limit on the number of features, so k must be 0; "
                         "use mode 'L0L1L2' to impose ||b||_0 <= k, or drop k")
    if mode in L0_MODES and c.active_set:
        k_max = int(cs.k.max())
        s = active_set_size(c, k_max, p)
        if s < k_max:
            raise ValueError(f"the active set has {s} features but the largest k is {k_max}; set "
                             f"active_set_fixed_size (currently {c.as_size}) to at least {k_max}, or leave it "
                             f"None so that the size max(active_set_min_size, active_set_size_multiplier * k) is used")
    if c.vm_solver == "cg" and np.any(cs.lambda1 > 0):
        raise ValueError("value_solver='conjugate_gradient' needs lambda1 = 0 for every configuration; "
                         "use 'auto' or 'proximal_gradient'")
    if mode in L0_MODES and not c.value_mod:
        on = [n for n, v in (("pair_swaps", c.pair_swaps), ("kkt_refinement", c.kkt_refine)) if v]
        if on:
            raise ValueError("value_modification=False needs " + " and ".join(f"{n}=False" for n in on)
                             + " (both refit with value modification)")
    if np.any(cs.init >= 0):
        if inits is None:
            raise ValueError("some configurations have init >= 0 but no `inits` array was passed to fit()")
        if int(cs.init.max()) >= inits.shape[0]:
            raise ValueError(f"init index {int(cs.init.max())} out of range for {inits.shape[0]} starting points")


def _chunk_size(C, p, n, s, itemsize, budget, full_width_enet=False):
    """B, V, grad and top-k buffers plus one (n x s) block per configuration. Full-width
    L1+L2 with Dynamic Shrinking and FISTA keeps about 10 (C, p) tensors alive at once."""
    per_cfg = itemsize * ((10 if full_width_enet else 6) * p + n + 3 * n * s)
    return max(1, min(C, budget // per_cfg))


def _chunks(order_k, cs, by_k):
    """Contiguous slices of the k-sorted order; with by_k, never mixing two values of k."""
    C = len(order_k)
    if not by_k:
        return [(a, min(a + cs, C)) for a in range(0, C, cs)]
    out, a = [], 0
    while a < C:
        b = a
        while b < C and order_k[b] == order_k[a]:
            b += 1
        out += [(x, min(x + cs, b)) for x in range(a, b, cs)]
        a = b
    return out


# ---------------------------------------------------------------------------- one chunk

def _solve_l0_chunk(design, ks, l1, l2, eta_user, B0, sig2, c, cd, use_as, rec=None):
    info = {}
    dev = design.device
    auto = torch.isnan(eta_user)
    etas = eta_user.clone()
    if bool(auto.any()):
        if c.eta_rule == "ladder":
            if bool(auto.all()):
                etas, einfo = ladder_eta(design, ks, l1, l2, sig2, c)
            else:
                r = auto.nonzero().squeeze(1)
                etas[r], einfo = ladder_eta(design, ks[r], l1[r], l2[r], sig2, c)
            info.update(einfo)
        else:
            etas = torch.where(auto, fraction_eta(sig2, l2, c.eta_fraction), etas)
    s_c = active_set_size(c, int(ks.max()), design.p) if use_as else 0

    def select(idx, eta_b):
        b0 = None if B0 is None else B0[idx].clone()
        if rec is not None:
            rec.reset(idx)
        if use_as:
            out = select_active_set(design, ks[idx], l1[idx], l2[idx], eta_b, s_c, c, cd, B0=b0, rec=rec, rec_rows=idx)
        else:
            out = select_full(design, ks[idx], l1[idx], l2[idx], eta_b, c, cd, B0=b0, rec=rec, rec_rows=idx)
        if rec is not None:
            rec.set_selected(idx, out[0])
        return out

    allrows = torch.arange(ks.shape[0], device=dev)
    B, sinfo = select(allrows, etas)
    info.update(sinfo)
    if c.value_mod:
        B, vinfo = value_modification(design, B, ks, l1, l2, c, cd, sig2=sig2)
        info.update(vinfo)
    yy = design.yy
    retried = 0
    if c.divergence_guard:
        for t in range(1, c.max_retry + 1):
            obj = design.objective(B, l1, l2)
            bad = ~torch.isfinite(obj) | (obj > yy * (1 + 1e-5))
            if not bool(bad.any()):
                break
            idx = bad.nonzero().squeeze(1)
            retried += idx.numel()
            Bb, _ = select(idx, etas[idx] * 0.5 ** t)
            if c.value_mod:
                Bb, _ = value_modification(design, Bb, ks[idx], l1[idx], l2[idx], c, cd, sig2=sig2,
                                           vm_scale=0.5 ** t)
            B[idx] = Bb
    info["diverged_resolved"] = retried
    if c.kkt_refine:
        B, kinfo = kkt_refine(design, B, ks, l1, l2, etas, s_c, c, cd, sig2=sig2)
        info.update(kinfo)
    obj = design.objective(B, l1, l2)
    info["still_diverged"] = int((~torch.isfinite(obj) | (obj > yy * (1 + 1e-5))).sum())
    return B, etas, info


def _pair_swap_pass(design, coef_sorted, ks_all, l1_all, l2_all, c, cd, csq, sig2):
    """Pair swaps as a separate pass over all configurations (in k-sorted order), chunked to
    pair_swaps_memory_budget_gb with the largest k overall, as in the Section 5 runs.
    Returns (triplets, F before swaps, info)."""
    dev, dtype = design.device, design.dtype
    p, n = design.p, design.n
    C = coef_sorted.C
    kmax = int(ks_all.max())
    per_cfg = 4 * (6 * p + 3 * kmax * n + 2 * c.ps_add * n + 400 * 28 * 8)
    cs = max(1, min(C, c.ps_chunk_bytes // per_cfg))
    trip, Fb = [], []
    agg = {"ps_chunk": cs, "ps_rounds": 0, "ps_still_improving": 0, "ps_moves_max": 0}
    for a in range(0, C, cs):
        sl = slice(a, a + cs)
        B = coef_sorted.torch_dense(a, a + cs, device=dev, dtype=dtype)
        B, inf = pair_swaps(design, B, ks_all[sl], l1_all[sl], l2_all[sl], c, cd, csq, sig2)
        Fb.append(inf["ps_F_before"].double().cpu())
        nzr, nzc = B.nonzero(as_tuple=True)
        trip.append((nzr.cpu() + a, nzc.cpu(), B[nzr, nzc].cpu()))
        agg["ps_rounds"] = max(agg["ps_rounds"], inf["ps_rounds"])
        agg["ps_still_improving"] += inf["ps_still_improving"]
        agg["ps_moves_max"] = max(agg["ps_moves_max"], inf["ps_moves_max"])
        del B
    return trip, torch.cat(Fb), agg


def _triplets_to_coef(trip, C, p, row_map=None):
    r = torch.cat([t[0] for t in trip])
    col = torch.cat([t[1] for t in trip])
    v = torch.cat([t[2] for t in trip])
    rows = r.numpy() if row_map is None else row_map[r.numpy()]
    return SparseCoef(C, p, rows, col.numpy(), v.double().numpy())


def _plan(cs, mode, c, p, n, dev, dtype):
    """Sort by k (similar k share a chunk) and cut into chunks sized to the memory budget.
    Shared by fit and refit, so both batch configurations identically."""
    C = len(cs)
    order = sorted(range(C), key=lambda i: cs.k[i])
    o = np.asarray(order, dtype=np.int64)
    ks_all = torch.as_tensor(cs.k[o], device=dev)
    l1_all = torch.as_tensor(cs.lambda1[o], device=dev, dtype=dtype)
    l2_all = torch.as_tensor(cs.lambda2[o], device=dev, dtype=dtype)
    l1l2 = mode == "L1L2"
    use_as = (not l1l2) and c.active_set
    s = active_set_size(c, int(ks_all.max()), p) if use_as else 0
    w = (2000 if c.enet_active_set else 0) if l1l2 else max(s, int(ks_all.max()))
    itemsize = torch.empty((), dtype=dtype).element_size()
    csz = c.chunk_size or _chunk_size(C, p, n, w, itemsize, c.mem_budget_bytes,
                                      full_width_enet=(l1l2 and not c.enet_active_set))
    chunks = _chunks(cs.k[o], csz, use_as and not c.as_batch_across_k)
    return o, ks_all, l1_all, l2_all, use_as, csz, chunks


def _solve(design, cs, mode, c, sig2, B0_all_fn, csq, timings):
    """All chunks. Returns (SparseCoef in the given order, etas, F_before or None, infos, chunk
    size, trajectories or None)."""
    dev, dtype = design.device, design.dtype
    p, n = design.p, design.n
    C = len(cs)
    cd = ShrinkingSchedule.from_config(c)
    l1l2 = mode == "L1L2"
    o, ks_all, l1_all, l2_all, use_as, csz, chunks = _plan(cs, mode, c, p, n, dev, dtype)
    eta_all = torch.as_tensor(cs.eta[o], device=dev, dtype=dtype)
    init_all = cs.init[o]
    trip, infos = [], []
    trajs = [] if (c.record_trajectory and not l1l2) else None
    etas_out = torch.full((C,), float("nan"), dtype=torch.float64)
    for a, b in chunks:
        sl = slice(a, b)
        ks, l1, l2 = ks_all[sl], l1_all[sl], l2_all[sl]
        B0 = B0_all_fn(init_all[a:b])
        if l1l2:
            if c.enet_active_set:
                B, info = enet_working_set(design, l1, l2, c, cd)
            else:
                e_def = (0.5 if c.enet_accel else 0.9) / (sig2 + l2)
                e = torch.where(torch.isnan(eta_all[sl]), e_def, eta_all[sl])
                B, info = enet_full(design, l1, l2, sig2, c, cd, B0=B0, etas=e)
        else:
            rec = None
            if trajs is not None:
                rec = Recorder(int(ks.shape[0]), int(ks.max()), p, dev, dtype, design.yy)
            B, etas, info = _solve_l0_chunk(design, ks, l1, l2, eta_all[sl], B0, sig2, c, cd, use_as, rec)
            etas_out[a:b] = etas.double().cpu()
            if rec is not None:
                trajs += rec.export()
                del rec
        nzr, nzc = B.nonzero(as_tuple=True)
        trip.append((nzr.cpu() + a, nzc.cpu(), B[nzr, nzc].cpu()))
        infos.append({"configs": int(ks.shape[0]), **info})
        del B
    inv = np.argsort(o)
    Fb_np = None
    if c.pair_swaps and not l1l2:
        _sync(dev)
        t0 = time.perf_counter()
        coef_sorted = _triplets_to_coef(trip, C, p)
        trip, Fb, pinfo = _pair_swap_pass(design, coef_sorted, ks_all, l1_all, l2_all, c, cd, csq, sig2)
        _sync(dev)
        timings["pair_swaps_s"] = time.perf_counter() - t0
        infos.append({"pair_swaps": pinfo})
        Fb_np = Fb.numpy()[inv]
    coef = _triplets_to_coef(trip, C, p, row_map=o)
    if trajs is not None:
        trajs = [trajs[i] for i in inv]
    return coef, etas_out.numpy()[inv], Fb_np, infos, csz, trajs


# ---------------------------------------------------------------------------- public API

def fit(X, y, configs=None, *, mode=None, config: ParaDeAlConfig = None, inits=None,
        k=None, lambda1=None, lambda2=None, eta=None, init=None, **options) -> Result:
    """Solve min ||y - X b||^2 + lambda1 ||b||_1 + lambda2 ||b||_2^2  s.t. ||b||_0 <= k for
    every configuration at once.

    Parameters
    ----------
    X : (n, p) array or tensor, standardized (see ``standardization``; ``paradeal.standardize``).
    y : (n,) array or tensor (centered, as in the paper).
    configs : a ``ConfigSet`` (from ``paradeal.grid`` or ``paradeal.tuples``), a dict of value
        lists (grid), or a list of dicts (tuples). Alternatively give ``k``, ``lambda1``,
        ``lambda2``, ``eta``, ``init`` as value lists, and their grid is used.
    mode : "L0L1", "L0L2", "L0L1L2", or "L1L2" (also "L0+L1" etc.); inferred if None
        (all k = 0 -> L1L2; all lambda1 = 0 -> L0L2; all lambda2 = 0 -> L0L1; else L0L1L2).
    config : a ``ParaDeAlConfig``; defaults to ``ParaDeAlConfig()``, the final Section 5
        configuration (for mode L0L1L2 see ``ParaDeAlConfig.section5``).
    inits : optional (m, p) array of starting points beta_0, indexed by each configuration's
        ``init`` (-1 = zeros).
    **options : flat option overrides, e.g. ``gradient="gram"``, ``active_set=False``,
        ``active_set_size_multiplier=5``, ``pair_swaps=False`` (see ``ParaDeAlConfig.describe()``).

    Returns
    -------
    Result with sparse coefficients, objectives (float64), support sizes, step sizes,
    runtime, timings and peak device memory.
    """
    cfg = ParaDeAlConfig() if config is None else config
    if options:
        cfg = cfg.replace(**options)
    if configs is None:
        if all(v is None for v in (k, lambda1, lambda2)):
            raise ValueError("give `configs`, or value lists k=..., lambda1=..., lambda2=...")
        cs = grid(k=k, lambda1=lambda1, lambda2=lambda2, eta=eta, init=init)
    else:
        if any(v is not None for v in (k, lambda1, lambda2, eta, init)):
            raise ValueError("give either `configs` or k/lambda1/lambda2/eta/init, not both")
        cs = as_configset(configs)
    mode = _infer_mode(cs) if mode is None else normalize_mode(mode)
    c = cfg.internal()
    dev, dtype = _device(c.device), _DT[c.dtype]

    Xt = _to_tensor(X, dev, dtype)
    if Xt.ndim != 2:
        raise ValueError(f"X must be 2-D (n, p), got shape {tuple(Xt.shape)}")
    n, p = Xt.shape
    yt = _to_tensor(y, dev, dtype).reshape(-1)
    if yt.shape[0] != n:
        raise ValueError(f"y has {yt.shape[0]} entries, X has {n} rows")
    XT = Xt.T.contiguous()
    del Xt
    inits_t = None if inits is None else _to_tensor(inits, dev, dtype)
    if inits_t is not None and (inits_t.ndim != 2 or inits_t.shape[1] != p):
        raise ValueError(f"inits must have shape (m, {p})")
    _validate(cs, mode, c, inits_t, p)
    if c.standardization is not None:
        _check_standardized_torch(XT, c.standardization, c.standardization_tol)
    if mode in L0_MODES and c.pair_swaps:
        if c.standardization is not None:
            csq = column_sq_norm(c.standardization, n)
        else:
            nrm = XT.double().pow(2).sum(1)
            live = nrm[nrm > 0]
            csq = float(live.mean()) if live.numel() else 1.0
            if live.numel() and float((live / csq - 1).abs().max()) > 1e-3:
                raise ValueError("pair swaps need columns of equal norm; standardize X or set pair_swaps=False")
    else:
        csq = 1.0

    def B0_fn(idx):
        if inits_t is None or np.all(idx < 0):
            return None
        out = torch.zeros(len(idx), p, device=dev, dtype=dtype)
        sel = np.nonzero(idx >= 0)[0]
        out[torch.as_tensor(sel, device=dev)] = inits_t[torch.as_tensor(idx[sel], device=dev)]
        return out

    with _tf32(c.allow_tf32):
        if c.warmup and dev.type == "cuda":           # untimed warm-up (CUDA context, kernels)
            pw = min(p, 2000)
            wcs = cs.subset(np.arange(min(2, len(cs))))
            wcs.k = np.minimum(wcs.k, pw)
            wd = Design(XT[:pw].contiguous(), yt)
            _solve(wd, wcs, mode, c, 1.0, lambda idx: None, csq, {})
            del wd
            _sync(dev)
        resident = None
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)
            resident = torch.cuda.memory_allocated(dev)
        timings = {}
        _sync(dev)
        t0 = time.perf_counter()
        design = Design(XT, yt, gram=c.gram)
        sig2 = sigma2_full(design, c.sigma_power_iters, c.sigma_power_tol, c.seed)
        _sync(dev)
        timings["setup_s"] = time.perf_counter() - t0
        coef, etas, Fb, infos, csz, trajs = _solve(design, cs, mode, c, sig2, B0_fn, csq, timings)
        _sync(dev)
        runtime = time.perf_counter() - t0
        peak = None if dev.type != "cuda" else torch.cuda.max_memory_allocated(dev) - resident
    timings["total_s"] = runtime
    obj = objective(XT.T, yt, coef, cs.lambda1, cs.lambda2, device=dev)
    return Result(coef=coef, configs=cs, mode=mode, objective=obj, support_size=coef.nnz(), eta=etas,
                  runtime_s=runtime, timings=timings, peak_memory_bytes=peak, resident_memory_bytes=resident,
                  chunk_size=csz, sigma_max_sq=sig2, info=infos, objective_before_swaps=Fb,
                  trajectory=trajs)


def _as_rows(obj, C, p, name):
    """Supports or coefficients given as a SparseCoef, a dense (C, p) array/tensor, or a list of
    per-row arrays -> list of numpy arrays (indices for supports, values for coefficients)."""
    if isinstance(obj, SparseCoef):
        return [obj.row(c) for c in range(obj.C)], True
    if isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray) and obj.ndim == 2 and obj.shape[1] == p and obj.dtype != object:
        return [(np.nonzero(r)[0], r[np.nonzero(r)[0]]) for r in obj], True
    return [np.asarray(r) for r in obj], False


def refit(X, y, supports, lambda1, lambda2, *, config: ParaDeAlConfig = None, init_coef=None, k=None,
          **options) -> Result:
    """Value modification (Section 2.2.2) on caller-given supports, batched over rows.

    Solves, for every row c, min ||y - X b||^2 + lambda1_c |b|_1 + lambda2_c |b|^2 with b_j = 0
    outside supports[c], with exactly the value-modification code of ``fit`` (same solvers,
    tolerance, step bound, memory strategy, shrinking, and chunking). No support selection,
    divergence guard or pair swaps.

    Parameters
    ----------
    supports : list of index arrays (sizes may differ), a SparseCoef, or a dense (C, p) array
        (its nonzero pattern).
    lambda1, lambda2 : scalars or length-C arrays.
    init_coef : starting coefficients (warm start): a SparseCoef or dense (C, p) array, or a list
        of value arrays aligned with ``supports``. Default: zeros on the support.
    k : per-row cardinality used for batching (padding width and chunking, as in ``fit``);
        default the support sizes. Must be >= each support size. Passing ``fit``'s k together
        with its support-selection output (``Result.trajectory[c].selected_*``) reproduces
        ``fit``'s coefficients before pair swaps bitwise (unless the divergence guard re-solved
        the configuration).
    config, **options : as in ``fit`` (only compute, data check, shrinking, and value
        modification options matter).

    Returns a Result with mode "refit" (eta is nan; no pair swaps).
    """
    cfg = ParaDeAlConfig() if config is None else config
    if options:
        cfg = cfg.replace(**options)
    c = cfg.internal()
    dev, dtype = _device(c.device), _DT[c.dtype]
    Xt = _to_tensor(X, dev, dtype)
    if Xt.ndim != 2:
        raise ValueError(f"X must be 2-D (n, p), got shape {tuple(Xt.shape)}")
    n, p = Xt.shape
    yt = _to_tensor(y, dev, dtype).reshape(-1)
    if yt.shape[0] != n:
        raise ValueError(f"y has {yt.shape[0]} entries, X has {n} rows")
    XT = Xt.T.contiguous()
    del Xt
    sup, paired = _as_rows(supports, None, p, "supports")
    sup = [r[0] if paired else r for r in sup]
    sup = [np.asarray(r, dtype=np.int64).reshape(-1) for r in sup]
    C = len(sup)
    if C == 0:
        raise ValueError("no supports given")
    for r in sup:
        if r.size and (r.min() < 0 or r.max() >= p):
            raise ValueError(f"support indices must be in [0, {p})")
        if np.unique(r).size != r.size:
            raise ValueError("a support contains repeated indices")
    vals = None
    if init_coef is not None:
        rows, paired_v = _as_rows(init_coef, C, p, "init_coef")
        if len(rows) != C:
            raise ValueError(f"init_coef has {len(rows)} rows, supports has {C}")
        vals = []
        for c_, r in enumerate(rows):
            v = np.zeros(sup[c_].size)
            if paired_v:
                pos = {int(j): i for i, j in enumerate(sup[c_])}
                for j, x in zip(*r):
                    if int(j) not in pos:
                        raise ValueError(f"init_coef row {c_} is nonzero outside its support")
                    v[pos[int(j)]] = x
            else:
                v = np.asarray(r, dtype=np.float64).reshape(-1)
                if v.size != sup[c_].size:
                    raise ValueError(f"init_coef row {c_} has {v.size} values for a support of {sup[c_].size}")
            vals.append(v)
    sizes = np.array([r.size for r in sup], dtype=np.int64)
    kk = np.maximum(sizes, 1) if k is None else np.broadcast_to(np.asarray(k, dtype=np.int64), (C,)).copy()
    if np.any(kk < sizes):
        raise ValueError("k must be at least the size of each support")
    l1 = np.broadcast_to(np.asarray(lambda1, dtype=np.float64), (C,)).copy()
    l2 = np.broadcast_to(np.asarray(lambda2, dtype=np.float64), (C,)).copy()
    cs = ConfigSet(kk, l1, l2, np.full(C, np.nan), np.full(C, -1, dtype=np.int64))
    if c.vm_solver == "cg" and np.any(l1 > 0):
        raise ValueError("value_solver='conjugate_gradient' needs lambda1 = 0 for every row")
    if c.standardization is not None:
        _check_standardized_torch(XT, c.standardization, c.standardization_tol)
    with _tf32(c.allow_tf32):
        _sync(dev)
        t0 = time.perf_counter()
        design = Design(XT, yt, gram=c.gram)
        sig2 = sigma2_full(design, c.sigma_power_iters, c.sigma_power_tol, c.seed) if c.vm_step == "global" else None
        cd = ShrinkingSchedule.from_config(c)
        o, ks_all, l1_all, l2_all, _, csz, chunks = _plan(cs, "L0L1L2", c, p, n, dev, dtype)
        trip, infos = [], []
        for a, b in chunks:
            rows = o[a:b]
            m = b - a
            Bc = torch.zeros(m, p, device=dev, dtype=dtype)
            supp = torch.zeros(m, p, dtype=torch.bool, device=dev)
            ri = np.repeat(np.arange(m), sizes[rows])
            ci = np.concatenate([sup[r] for r in rows]) if sizes[rows].sum() else np.zeros(0, dtype=np.int64)
            ri_t, ci_t = torch.as_tensor(ri, device=dev), torch.as_tensor(ci, device=dev)
            supp[ri_t, ci_t] = True
            if vals is not None and ci.size:
                Bc[ri_t, ci_t] = torch.as_tensor(np.concatenate([vals[r] for r in rows]), device=dev, dtype=dtype)
            explicit = None if (vals is not None and bool(((Bc != 0) == supp).all())) else supp
            B, info = value_modification(design, Bc, ks_all[a:b], l1_all[a:b], l2_all[a:b], c, cd, sig2=sig2,
                                         support=explicit)
            nzr, nzc = B.nonzero(as_tuple=True)
            trip.append((nzr.cpu() + a, nzc.cpu(), B[nzr, nzc].cpu()))
            infos.append({"configs": m, **info})
            del B, Bc, supp
        coef = _triplets_to_coef(trip, C, p, row_map=o)
        _sync(dev)
        runtime = time.perf_counter() - t0
    obj = objective(XT.T, yt, coef, l1, l2, device=dev)
    return Result(coef=coef, configs=cs, mode="refit", objective=obj, support_size=coef.nnz(),
                  eta=np.full(C, np.nan), runtime_s=runtime, timings={"total_s": runtime}, chunk_size=csz,
                  sigma_max_sq=float("nan") if sig2 is None else sig2, info=infos)


def objective(X, y, B, lambda1, lambda2, device="cpu", block=256):
    """F(b) = ||y - X b||^2 + lambda1 ||b||_1 + lambda2 ||b||_2^2 for every row of B, in float64.

    B: dense (C, p) array/tensor, a single (p,) vector, or a SparseCoef. lambda1, lambda2:
    scalars or length-C arrays. Returns a float64 numpy array of length C."""
    dev = torch.device(device) if not isinstance(device, torch.device) else device
    Xd = _to_tensor(X, dev, torch.float64)
    yd = _to_tensor(y, dev, torch.float64).reshape(-1)
    if not isinstance(B, SparseCoef):
        Bn = B.detach().cpu().numpy() if isinstance(B, torch.Tensor) else np.asarray(B)
        B = SparseCoef.from_dense(np.atleast_2d(Bn))
    C = B.C
    l1 = np.broadcast_to(np.asarray(lambda1, dtype=np.float64), (C,))
    l2 = np.broadcast_to(np.asarray(lambda2, dtype=np.float64), (C,))
    out = []
    for s in range(0, C, block):
        b = B.torch_dense(s, s + block, device=dev)
        r = yd.unsqueeze(0) - b @ Xd.T
        f = (r * r).sum(1) + torch.as_tensor(l1[s:s + block].copy(), device=dev) * b.abs().sum(1) \
            + torch.as_tensor(l2[s:s + block].copy(), device=dev) * (b * b).sum(1)
        out.append(f.cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)
