"""Dynamic Shrinking kernel timed in Section 4.2 (Table 4).

Section 4.2 times this standalone kernel (Algorithm 6 around one hard-soft thresholding
update with a relative-change tolerance), not the full `paradeal.fit` pipeline. The kernel
follows the implementation used for the paper.

Convention for s (as in Table 4 and the worked example of Section 3.1): s is the fraction of
the currently running trajectories that is still running when a resize fires. The trigger is
`a <= s * a_c`, so s = 0.99 compacts as soon as 1% have finished and s = 0.25 waits until 75%
have. Predicted gathers: log(C / n_min) / log(1 / s).
  * Algorithm 6, line 16, is written as `a <= (1 - s) a_c`, the complementary convention.
  * The package option `shrinking_shrink_fraction` is the share that must FINISH, i.e.
    shrink_fraction = 1 - s (the package default 0.05 is s = 0.95).
s = 1 with skip_noop=True is the "1 (guarded)" row (Only Unstabilized without no-op gathers).
s = None is the Flag Approach.

Contract: P(B, H, tuple_form) -> B_new (one parallel iteration), T(B_old, B_new, H) -> bool (a,).
"""
import inspect

import torch

__all__ = ['dynamic_shrinking', 'standardize', 'check_standardized']


# --------------------------------------------------------------------------------------
# hyperparameter bookkeeping
# --------------------------------------------------------------------------------------

def _compact(H, keep, n_rows, where='H'):
    """Select rows `keep` from every per-configuration entry of `H`.

    `H` holds the *hyperparameter lists* and nothing else: every tensor in it is taken to
    be per-configuration and is compacted in step with the working tensor, so row j of `H`
    always describes row j of `B`. A tensor whose leading axis is not the live count is an
    error rather than a silent pass-through -- the alternative, inferring which entries are
    per-configuration from their shape, misfires exactly when p or n happens to equal the
    number of configurations, and does so by quietly corrupting the data.

    Shared problem data -- X, X^T y, a scalar k -- does not belong here; close over it in
    `P` instead. Non-tensor entries (a Python int, a string, None) are passed through, so a
    shared scalar in `H` is still tolerated.

    `H` may be None, a tensor, a list/tuple, or a dict.
    """
    def one(v, name):
        if not torch.is_tensor(v):
            return v
        if v.ndim < 1 or v.shape[0] != n_rows:
            raise ValueError(
                f'{where}[{name}] has leading axis {tuple(v.shape)[:1] or "()"}, expected '
                f'{n_rows} (one entry per live configuration). H holds per-configuration '
                f'lists only; close over shared data such as X in P instead.')
        return v[keep]

    if H is None:
        return None
    if torch.is_tensor(H):
        return one(H, '')
    if isinstance(H, dict):
        return {k: one(v, k) for k, v in H.items()}
    if isinstance(H, (list, tuple)):
        return type(H)(one(v, i) for i, v in enumerate(H))
    return H


def _arity(fn, n_max):
    """Number of positional parameters `fn` accepts, capped at `n_max`.

    Lets `P` and `T` be written with or without their trailing argument. A callable with
    *args, or one whose signature cannot be read (a builtin, a C-level op), is assumed to
    take the full count.
    """
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return n_max
    if any(q.kind is inspect.Parameter.VAR_POSITIONAL for q in params):
        return n_max
    n = sum(q.kind in (inspect.Parameter.POSITIONAL_ONLY,
                       inspect.Parameter.POSITIONAL_OR_KEYWORD) for q in params)
    return min(n, n_max)


# --------------------------------------------------------------------------------------
# the algorithm
# --------------------------------------------------------------------------------------

def dynamic_shrinking(B, H, P, T, s=0.5, n_min=100, max_iters=1000, record=False,
                      profile=False, skip_noop=True):
    """Run `P` on every configuration until each meets `T`, compacting the working tensor
    geometrically as trajectories retire.

    Parameters
    ----------
    B : (C, ...) tensor
        The prod(C) initial betas. The leading axis is the configuration axis; ParaDeAl's
        7-D grid form must be flattened to this tuple form before entry, since after the
        first resize the rows are no longer a cross product.
    H : None | tensor | list | tuple | dict
        The hyperparameter lists. Every tensor in it must have one entry per configuration
        and is compacted at every resize; non-tensor entries pass through. Shared problem
        data belongs in `P`'s closure, not here -- see `_compact`.
    P : callable
        `P(B, H, tuple_form) -> B_new`, one iteration in parallel over every row of `B`.
        Must be shape-preserving.
    T : callable
        `T(B_old, B_new, H) -> bool (a,)`, the convergence test, True where a trajectory
        has *just* met its tolerance. Rows already retired are masked out by the caller,
        so `T` need not track them itself.
    s : float or None
        Shrink factor: the proportion of the currently-active trajectories still LEFT when
        a resize fires, so the working tensor is cut to a factor s of its size each time.
        s = 1/2 halves it, s = 1/4 quarters it, s = 3/4 trims a quarter off. A smaller s
        therefore demands that MORE configurations finish before paying for a gather, which
        buys fewer, larger resizes -- log(C / n_min) / log(1 / s) of them in total. `None`
        or 0 disables shrinking entirely, leaving the plain Flag Approach -- the A/B arm
        when measuring what shrinking buys. s = 1 resizes as soon as anything retires,
        which is the Only-Unstabilized strategy (the "1 (guarded)" row of Table 4 with
        skip_noop=True). This is the convention of Table 4.
    n_min : int
        Floor. Below this many live trajectories the surviving problem is small enough that
        further bookkeeping costs more than the arithmetic it saves, so resizing stops.
    max_iters : int
        Iteration cap M (M_SS for support selection). Trajectories still live at the cap
        keep their current iterate.
    record : bool
        Collect the live-count trajectory. Costs a host read per iteration on top of the
        one the stopping rule already needs; use on an untimed run only.
    profile : bool
        Time each iteration and each resize with CUDA events, so the cost of a gather can
        be read against the cost of an iteration at the same tensor size. The events are
        recorded asynchronously and only read after the loop, so the perturbation is the
        event creation itself (a few microseconds per iteration); absolute times are very
        slightly inflated, ratios are not.
    skip_noop : bool
        Require that at least one trajectory has actually retired since the last resize
        before paying for a gather. Because B_S always carries exactly a_c rows between
        resizes, that condition is simply `a < a_c`. For s < 1 the trigger `a <= s * a_c`
        already implies it, so this changes nothing; it matters only at s = 1, which is
        Only-Unstabilized -- pruning at every iteration. Without it, s = 1 also gathers on
        iterations where nothing retired, compacting the tensor to its own size for no
        gain. Set False only to reproduce that unguarded behavior for comparison.

    Returns
    -------
    B_F : (C, ...) tensor
        The final beta for each configuration, at the iteration it converged.
    info : dict
        converged  (C,) bool   -- met `T` before the cap
        iters_of   (C,) long   -- iteration at which each converged, `max_iters` if it did not
        n_iters    int         -- iterations actually run
        n_shrinks  int         -- resizes performed, O(log prod(C))
        trace      list        -- [(iteration, live, rows in working tensor)] if `record`
    """
    if B.ndim < 1:
        raise ValueError('B must have a leading configuration axis')
    if s is not None and not 0.0 <= s <= 1.0:
        raise ValueError(f's must lie in [0, 1], got {s}')

    C = B.shape[0]
    dev = B.device
    shrinking = bool(s)

    p_arity, t_arity = _arity(P, 3), _arity(T, 3)

    _compact(H, torch.ones(C, dtype=torch.bool, device=dev), C)   # shape check, discarded

    # --- line 1-6 of the pseudocode -----------------------------------------------------
    B_S = B.clone()                                              # working tensor
    B_F = torch.zeros_like(B)                                    # filled in as rows retire
    iota = torch.arange(C, device=dev)                           # row of B_F each row owns
    alpha = torch.ones(C, dtype=torch.bool, device=dev)          # still running?
    tau = torch.full((C,), -1, dtype=torch.long, device=dev)     # iteration each retired at,
    stop = torch.full((C,), -1, dtype=torch.long, device=dev)    # ...and the same over B_F
    a = a_c = C                                                  # live now / at last resize
    tuple_form = False

    n_shrinks, trace = 0, []
    it = 0

    cuda_prof = profile and B.is_cuda
    iter_ev, resize_ev = [], []

    def _ev():
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        return e0, e1

    while it < max_iters:
        it += 1

        # --- line 8-9: one parallel iteration, then the flag ----------------------------
        if cuda_prof:
            e0, e1 = _ev()
        B_N = P(B_S, H, tuple_form) if p_arity >= 3 else P(B_S, H)
        if B_N.shape != B_S.shape:
            raise ValueError(f'P is not shape-preserving: {tuple(B_S.shape)} -> '
                             f'{tuple(B_N.shape)}')

        delta = T(B_S, B_N, H) if t_arity >= 3 else T(B_S, B_N)
        if delta.shape != alpha.shape:
            raise ValueError(f'T returned shape {tuple(delta.shape)}, expected '
                             f'{tuple(alpha.shape)} (one flag per live configuration)')
        delta = delta.to(torch.bool) & alpha         # a retired row cannot retire again

        # --- line 10-11: freeze retired rows, no indexing -------------------------------
        view = alpha.view(-1, *([1] * (B_S.ndim - 1)))
        B_S = torch.where(view, B_N, B_S)
        tau = torch.where(delta, it, tau)
        alpha = alpha & ~delta
        a = int(alpha.sum())                         # the one host read the rule needs

        if cuda_prof:
            e1.record()
            iter_ev.append((e0, e1, int(B_S.shape[0])))

        if record:
            trace.append((it, a, int(B_S.shape[0])))

        # --- line 12-15: everything has converged ---------------------------------------
        if a == 0:
            break

        # --- line 16-21: the resize, incurred O(log prod C) times ------------------------
        if shrinking and a <= s * a_c and a >= n_min and (a < a_c or not skip_noop):
            if cuda_prof:
                r0, r1 = _ev()
            retired = ~alpha
            idx = iota[retired]
            B_F[idx] = B_S[retired]                  # retire every converged row at once
            stop[idx] = tau[retired]

            n_rows = B_S.shape[0]                    # width of H before the gather
            B_S = B_S[alpha].contiguous()            # the gather
            H = _compact(H, alpha, n_rows)
            iota = iota[alpha]
            tau = tau[alpha]
            alpha = torch.ones(a, dtype=torch.bool, device=dev)
            a_c = a
            n_shrinks += 1
            tuple_form = True                        # rows are no longer a cross product

            if cuda_prof:
                r1.record()
                resize_ev.append((r0, r1, n_rows, a))

    # --- line 23-24: whatever is left, converged or capped ------------------------------
    B_F[iota] = B_S
    stop[iota] = tau

    converged = stop >= 0
    iters_of = torch.where(converged, stop, torch.full_like(stop, max_iters))

    out = dict(converged=converged, iters_of=iters_of,
               n_iters=it, n_shrinks=n_shrinks, trace=trace)

    if cuda_prof:
        torch.cuda.synchronize()
        out['t_iter_ms'] = [(e0.elapsed_time(e1), rows) for e0, e1, rows in iter_ev]
        out['t_resize_ms'] = [(r0.elapsed_time(r1), before, after)
                              for r0, r1, before, after in resize_ev]
    return B_F, out


def standardize(X, eps=1e-12, unbiased=False):
    """Standardize a design matrix column-wise: every feature gets mean 0 and std 1.

    Constant columns have std 0 and would divide by zero, so the scale is clamped and they
    come back as all-zero features. `unbiased=False` uses the 1/n population std.
    """
    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, keepdim=True, unbiased=unbiased)
    return (X - mu) / sd.clamp_min(eps)


def check_standardized(X, tol=1e-4):
    """Confirm the columns really are mean 0, std 1."""
    mu, sd = X.mean(dim=0), X.std(dim=0, unbiased=False)
    return bool(mu.abs().max() < tol and (sd - 1).abs().max() < tol)
