"""Shared kernels for the Section 4.4 active set benchmark.

These kernels follow the implementation that produced Table 6 and Figure 4 of the paper. The benchmark times this specific standalone implementation, whose learning
rate selection (six candidates eta_pred x {1/16, ..., 2}, each tried for 10 iterations from one
representative starting point, Section 4.4) differs from the package's default 17-candidate
ladder, so it is implemented directly here instead of calling ``paradeal.fit``.

Data: n = 1000 i.i.d. Gaussian design (generated on the device with a seeded generator),
columns standardized to mean 0 / population std 1, a 50-sparse Gaussian signal, noise
scaled so that std(signal) / std(noise) = 5 (the paper's "SNR of 25" as a variance ratio).
Penalties lambda_1 = 1e-3 lambda_max (lambda_max = 2 ||X^T y||_inf) and
lambda_2 = 1e-3 sigma_max^2(X). Five starting points: zeros, ones, -ones, N(0,1), U(-1,1).
"""

import time

import torch

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
N = 1000
K_TRUE = 50
SNR = 5.0                   # std ratio (variance ratio 25)
K_VALS = [10, 50, 100]
A_MULTS = [2, 3, 4, 5, 8, 10, 15]
SEEDS = [0, 1, 2]
ETA_FRAC = 0.9              # of the stable bound 2 / L_0
L1_FRAC = 1e-3              # of lambda_max = 2 ||X^T y||_inf
L2_FRAC = 1e-3              # of sigma_max^2(X)
M_SS = 1000                 # iteration cap for support selection (Algorithm 1)
M_AS = 100                  # iteration cap for active set rounds
VM_ITERS = 2000             # value modification, for the quality comparison only
VM_TOL = 1e-8

INIT_NAMES = ['zeros', 'ones', 'neg_ones', 'gaussian', 'uniform']
C_BETA = len(INIT_NAMES)

# Learning-rate candidates of Section 4.4, centered on the prediction for a k-sparse iterate.
LADDER = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0]
PROBE_ITERS = 10
REP_ROW = 3        # the Gaussian start: one representative configuration probes for all


def sync():
    if DEV == 'cuda':
        torch.cuda.synchronize()


def gib(x):
    return x / 2 ** 30


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------

def standardize_(X, chunk=50000):
    """In place, column by column in chunks: every feature gets mean 0 and std 1."""
    for j in range(0, X.shape[1], chunk):
        blk = X[:, j:j + chunk]
        blk -= blk.mean(dim=0, keepdim=True)
        blk /= blk.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-12)
    return X


def check_standardized(X, tol=1e-3, chunk=50000):
    for j in range(0, X.shape[1], chunk):
        blk = X[:, j:j + chunk]
        if not (blk.mean(dim=0).abs().max() < tol
                and (blk.std(dim=0, unbiased=False) - 1).abs().max() < tol):
            return False
    return True


def power_method(matvec, rmatvec, dim, dev, iters=300, tol=1e-9, seed=0):
    """sigma_max^2 of an implicit matrix, from its action alone. Never forms M^T M."""
    g = torch.Generator(device=dev).manual_seed(seed)
    v = torch.randn(dim, device=dev, generator=g)
    v = v / v.norm()
    for _ in range(iters):
        w = rmatvec(matvec(v))
        nw = w.norm()
        if float(nw) == 0.0:
            return 0.0
        vn = w / nw
        if float((vn - v).norm()) < tol:
            v = vn
            break
        v = vn
    return float(v @ rmatvec(matvec(v)))


def sigma2_of(X, iters=300, seed=0):
    return power_method(lambda v: X @ v, lambda u: X.T @ u, X.shape[1], X.device,
                        iters=iters, seed=seed)


def build_data(p, rho, seed, n=N, block=2048):
    """Design matrix, response, X^T y and the true coefficients.

    rho = 0 (the paper) gives independent columns; rho > 0 gives AR(1) correlation
    rho^|i-j|, built blockwise so that no (p x p) object is ever formed.
    """
    g = torch.Generator(device=DEV).manual_seed(seed)
    X = torch.empty(n, p, device=DEV)
    if rho == 0.0:
        for j in range(0, p, block):
            b = min(block, p - j)
            X[:, j:j + b] = torch.randn(n, b, device=DEV, generator=g)
    else:
        scale = (1.0 - rho ** 2) ** 0.5
        e = torch.arange(block, device=DEV, dtype=torch.float32)
        U = torch.where(e.unsqueeze(1) <= e.unsqueeze(0), rho ** (e.unsqueeze(0) - e.unsqueeze(1)),
                        torch.zeros((), device=DEV))
        carry = torch.zeros(n, device=DEV)
        for j in range(0, p, block):
            b = min(block, p - j)
            Z = torch.randn(n, b, device=DEV, generator=g)
            blk = scale * (Z @ U[:b, :b]) + torch.outer(carry, rho ** (e[:b] + 1))
            X[:, j:j + b] = blk
            carry = blk[:, -1]
    standardize_(X)
    assert check_standardized(X), 'X is not standardized'
    beta_true = torch.zeros(p, device=DEV)
    idx = torch.randperm(p, device=DEV, generator=g)[:K_TRUE]
    beta_true[idx] = torch.randn(K_TRUE, device=DEV, generator=g)
    signal = X @ beta_true
    noise = torch.randn(n, device=DEV, generator=g)
    noise = noise * (signal.std() / (SNR * noise.std()))
    y = signal + noise
    return X, y, X.T @ y, beta_true


def starting_points(p, seed):
    g = torch.Generator(device=DEV).manual_seed(1000 + seed)
    return torch.stack([
        torch.zeros(p, device=DEV),
        torch.ones(p, device=DEV),
        -torch.ones(p, device=DEV),
        torch.randn(p, device=DEV, generator=g),
        2.0 * torch.rand(p, device=DEV, generator=g) - 1.0,
    ])


# --------------------------------------------------------------------------------------
# single-vector pieces (value modification for the quality comparison; diagnostics)
# --------------------------------------------------------------------------------------

def soft(v, t):
    return torch.sign(v) * torch.clamp(v.abs() - t, min=0.0)


def pre_threshold(X, XTy, beta, eta, l1, l2):
    """soft(beta - eta * grad F_D(beta), eta * l1) for a single vector."""
    grad = 2.0 * (X.T @ (X @ beta) - XTy) + 2.0 * l2 * beta
    return soft(beta - eta * grad, eta * l1)


def hard_k(V, k):
    out = torch.zeros_like(V)
    idx = V.abs().topk(k).indices
    out[idx] = V[idx]
    return out


def eta_for(sigma2, l2):
    return ETA_FRAC * 2.0 / (2.0 * (sigma2 + l2))


def value_modification(X, y, beta, l1, l2):
    """Proximal gradient on the support of beta (untimed; quality comparison only).

    Returns (beta_refit, objective F incl. both penalties, residual sum of squares)."""
    idx = (beta != 0).nonzero().squeeze(1)
    if idx.numel() == 0:
        return beta, float((y * y).sum()), float((y * y).sum())
    X_S = X[:, idx].contiguous()
    XTy_S = X_S.T @ y
    b = beta[idx].clone()
    eta = eta_for(sigma2_of(X_S), l2)
    for _ in range(VM_ITERS):
        b_new = soft(b - eta * (2.0 * (X_S.T @ (X_S @ b) - XTy_S) + 2.0 * l2 * b), eta * l1)
        if float((b_new - b).norm()) <= VM_TOL * max(float(b.norm()), 1e-12):
            b = b_new
            break
        b = b_new
    r = y - X_S @ b
    rss = float((r * r).sum())          # train error, without the penalty terms
    obj = rss + float(l1 * b.abs().sum() + l2 * (b * b).sum())
    out = torch.zeros_like(beta)
    out[idx] = b
    return out, obj, rss


# --------------------------------------------------------------------------------------
# batched primitives (prod C = 5 starting points, or 5 x C_l1)
# --------------------------------------------------------------------------------------

def _col(v, C):
    """A per-configuration scalar as a (C, 1) column, so it broadcasts over features."""
    return v.view(-1, 1) if torch.is_tensor(v) else v


def pre_threshold_full(X, XTy, B, etas, l1, l2):
    """soft(B - eta grad F_D(B), eta l1) at full width, for every configuration."""
    grad = 2.0 * ((X.T @ (X @ B.T)).T - XTy.unsqueeze(0)) + 2.0 * l2 * B
    e = etas.unsqueeze(1)
    return soft(B - e * grad, e * _col(l1, B.shape[0]))


def pre_threshold_block(XA, bA, XATy, etas, l1, l2):
    """The same update with a per-configuration (n x s) block XA."""
    grad = 2.0 * (torch.bmm(XA.transpose(1, 2), torch.bmm(XA, bA.unsqueeze(2))).squeeze(2)
                  - XATy) + 2.0 * l2 * bA
    e = etas.unsqueeze(1)
    return soft(bA - e * grad, e * _col(l1, bA.shape[0]))


def hard_k_rows(V, k):
    idx = V.abs().topk(k, dim=1).indices
    out = torch.zeros_like(V)
    out.scatter_(1, idx, V.gather(1, idx))
    return out


def eta_predicted(n, k, l2):
    """0.9 of the stable bound for a k-sparse iterate, sigma_k^2 = n (1 + sqrt(k/n))^2."""
    sigma2_k = n * (1.0 + (k / n) ** 0.5) ** 2
    return ETA_FRAC * 2.0 / (2.0 * (sigma2_k + l2))


def objective_rows(X, y, B, l1, l2):
    R = B @ X.T - y.unsqueeze(0)
    l1v = l1 if torch.is_tensor(l1) else torch.tensor(l1, device=B.device)
    return (R * R).sum(1) + l1v * B.abs().sum(1) + l2 * (B * B).sum(1)


def find_eta_full(X, y, XTy, B0, k, l1, l2, sigma2, probe=PROBE_ITERS, rep_row=REP_ROW):
    """Learning rate selection (Section 3.3 as set up in Section 4.4), full width.

    Try the six candidates around eta_pred in parallel for `probe` iterations from one
    representative starting point; keep the largest candidate that stays finite and is no
    worse than the smallest. One probe serves the whole batch (it depends on (k, lambda_2)).
    """
    C, p = B0.shape
    L = len(LADDER)
    center = eta_predicted(X.shape[0], k, l2)
    mult = torch.tensor(LADDER, device=DEV, dtype=torch.float32)
    B = B0[rep_row % C].unsqueeze(0).expand(L, p).clone()          # one start, L candidates
    l1_rep = l1[rep_row % C].expand(L) if torch.is_tensor(l1) else l1
    for _ in range(probe):
        B = hard_k_rows(pre_threshold_full(X, XTy, B, center * mult, l1_rep, l2), k)
    obj = objective_rows(X, y, B, l1_rep, l2)
    ok = torch.isfinite(obj) & (obj <= obj[0] + 1e-6 * obj[0].abs())
    idx = int(torch.where(ok, torch.arange(L, device=DEV),
                          torch.zeros(1, dtype=torch.long, device=DEV)).max())
    return torch.full((C,), float(center * mult[idx]), device=DEV), idx


def find_eta_block(XA, XATy, yb, bA, k, l1, l2, eta0, probe=PROBE_ITERS):
    """The same ladder on the per-configuration blocks X_A (first active set only)."""
    C, n, s = XA.shape
    L = len(LADDER)
    center = eta_predicted(n, k, l2)
    mult = torch.tensor(LADDER, device=DEV, dtype=torch.float32)
    r_ = REP_ROW % C
    XAr = XA[r_].unsqueeze(0).expand(L, n, s)                      # one block, L candidates
    l1_rep = l1[r_] if torch.is_tensor(l1) else l1
    B = bA[r_].unsqueeze(0).expand(L, s).clone()
    etas = (center * mult).unsqueeze(1)
    for _ in range(probe):
        pred = torch.bmm(XAr, B.unsqueeze(2))
        grad = 2.0 * (torch.bmm(XAr.transpose(1, 2), pred).squeeze(2)
                      - XATy[r_].unsqueeze(0)) + 2.0 * l2 * B
        V = soft(B - etas * grad, etas * l1_rep)
        idx = V.abs().topk(k, dim=1).indices
        B = torch.zeros_like(V).scatter_(1, idx, V.gather(1, idx))
    rr = torch.bmm(XAr, B.unsqueeze(2)).squeeze(2) - yb.unsqueeze(0)
    obj = (rr * rr).sum(1) + l1_rep * B.abs().sum(1) + l2 * (B * B).sum(1)
    ok = torch.isfinite(obj) & (obj <= obj[0] + 1e-6 * obj[0].abs())
    pick = int(torch.where(ok, torch.arange(L, device=DEV),
                           torch.zeros(1, dtype=torch.long, device=DEV)).max())
    return torch.full((C,), float(center * mult[pick]), device=DEV), pick


# --------------------------------------------------------------------------------------
# support selection (Algorithm 1) and active set (Algorithm 5), Flag Approach
# --------------------------------------------------------------------------------------

def support_selection_full(X, XTy, B, k, l1, l2, etas, max_iters=M_SS):
    """Algorithm 1 over all configurations at once, Flag Approach.

    A configuration stops when its support matches either the previous iteration's or the
    one two iterations back (so an alternating support stops as well).
    Returns (B, iterations of the batch, per-config iterations, hit_cap)."""
    S_old = B != 0
    S_older = torch.zeros_like(S_old)
    have_older = False
    running = torch.ones(B.shape[0], dtype=torch.bool, device=DEV)
    iters = torch.zeros(B.shape[0], device=DEV)
    for it in range(1, max_iters + 1):
        B_new = hard_k_rows(pre_threshold_full(X, XTy, B, etas, l1, l2), k)
        S_new = B_new != 0
        B = torch.where(running.unsqueeze(1), B_new, B)
        stable = (S_new == S_old).all(dim=1)
        if have_older:
            stable = stable | (S_new == S_older).all(dim=1)
        stable = stable & running
        iters = torch.where(stable, torch.full_like(iters, it), iters)
        running = running & ~stable
        S_older = torch.where(running.unsqueeze(1), S_old, S_older)
        S_old = torch.where(running.unsqueeze(1), S_new, S_old)
        have_older = True
        if not bool(running.any()):
            return B, it, iters, False
    return B, max_iters, iters, True


def support_selection_block(XA, XATy, bA, k, l1, l2, etas, max_iters=M_SS):
    """The same rule, including two-cycles, on the per-configuration blocks X_A."""
    S_old = bA != 0
    S_older = torch.zeros_like(S_old)
    have_older = False
    running = torch.ones(bA.shape[0], dtype=torch.bool, device=DEV)
    for it in range(1, max_iters + 1):
        b_new = hard_k_rows(pre_threshold_block(XA, bA, XATy, etas, l1, l2), k)
        S_new = b_new != 0
        bA = torch.where(running.unsqueeze(1), b_new, bA)
        stable = (S_new == S_old).all(dim=1)
        if have_older:
            stable = stable | (S_new == S_older).all(dim=1)
        stable = stable & running
        running = running & ~stable
        S_older = torch.where(running.unsqueeze(1), S_old, S_older)
        S_old = torch.where(running.unsqueeze(1), S_new, S_old)
        have_older = True
        if not bool(running.any()):
            return bA, it, False
    return bA, max_iters, True


def run_baseline_parallel(X, y, XTy, B0, k, l1, l2, sigma2, **_):
    """No active set: learning rate selection, then full-width support selection."""
    sync(); _t = time.perf_counter()
    etas, idx = find_eta_full(X, y, XTy, B0, k, l1, l2, sigma2)   # timed
    sync(); probe_s = time.perf_counter() - _t
    B, its, per_cfg, capped = support_selection_full(X, XTy, B0.clone(), k, l1, l2, etas)
    return B, dict(full_updates=its, rounds=0, inner_updates=0, capped=capped,
                   probe_seconds=probe_s,
                   per_cfg_updates=[int(v) for v in per_cfg.tolist()],
                   eta_mult=LADDER[int(idx)],
                   eta_full=float(etas.median()), eta_inner_med=None)


def run_active_set_parallel(X, y, XTy, B0, k, l1, l2, sigma2, s):
    """Algorithm 5 per configuration with |A| = s, all configurations carried together.

    Each configuration gathers its own (n x s) block (Resizing to Candidate Set: prod C is
    small here, and the union of unrelated active sets would be close to prod C * s)."""
    C, p = B0.shape
    sync(); _t = time.perf_counter()
    etas_full, idx_full = find_eta_full(X, y, XTy, B0, k, l1, l2, sigma2)  # timed
    sync(); probe_s = time.perf_counter() - _t
    eta_full = float(etas_full.median())
    eta0_anchor = eta_for(sigma2, l2)
    etas_A = None           # every round's A has the same size, so one probe serves all
    full_updates = 1
    inner_updates = 0
    eta_inner = []

    V = pre_threshold_full(X, XTy, B0, etas_full, l1, l2)                    # line 1
    B_w = V
    A_w = V.abs().topk(s, dim=1).indices.sort(dim=1).values                  # line 2
    A_o = torch.full_like(A_w, -1)
    A_older = torch.full_like(A_w, -2)   # two rounds back, so an alternating A also stops
    running = torch.ones(C, dtype=torch.bool, device=DEV)
    capped = False
    rounds = 0
    for i in range(1, M_AS + 1):                                             # line 3
        repeat = (A_w == A_o).all(dim=1) | (A_w == A_older).all(dim=1)
        running = running & ~repeat
        if not bool(running.any()):
            break
        rounds = i
        B_o = B_w                                                            # line 4
        XA = X.T[A_w].transpose(1, 2).contiguous()                           # line 5
        bA = B_o.gather(1, A_w)
        XATy = XTy[A_w]
        if etas_A is None:      # probe the ladder once, on the first active set
            sync(); _t = time.perf_counter()
            etas_A, idx_A = find_eta_block(XA, XATy, y, bA, k, l1, l2, eta0_anchor)
            sync(); probe_s += time.perf_counter() - _t
            eta_inner.append(float(etas_A.median()))
        bA, it_in, cap_in = support_selection_block(XA, XATy, bA, k, l1, l2, etas_A)
        inner_updates += it_in                                               # line 6
        capped = capped or cap_in
        B_o = torch.zeros(C, p, device=DEV)                                  # line 7
        B_o.scatter_(1, A_w, bA)
        V = pre_threshold_full(X, XTy, B_o, etas_full, l1, l2)               # line 8
        full_updates += 1
        B_new = hard_k_rows(V, k)
        stopped = ((B_new != 0) == (B_o != 0)).all(dim=1) & running          # line 9
        B_w = torch.where(running.unsqueeze(1), B_new, B_w)
        running = running & ~stopped
        if not bool(running.any()):
            break
        A_older = A_o                                                        # line 12
        A_o = A_w
        A_new = V.abs().topk(s, dim=1).indices.sort(dim=1).values
        A_w = torch.where(running.unsqueeze(1), A_new, A_w)
    return B_w, dict(full_updates=full_updates, rounds=rounds, probe_seconds=probe_s,
                     inner_updates=inner_updates, capped=capped, eta_full=eta_full,
                     eta_mult=LADDER[int(idx_full)],
                     eta_inner_med=(eta_inner[len(eta_inner) // 2] if eta_inner else None))


def timed(fn, X, y, XTy, B0, k, l1, l2, sigma2, s=None):
    """One timed run (no separate warm-up: the paper's numbers are medians over 3 seeds,
    one run each). 'seconds' = total incl. learning rate selection; 'solve_seconds'
    excludes it. Peak memory above what is allocated before the run."""
    if DEV == 'cuda':
        torch.cuda.empty_cache()
        sync()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
    sync()
    t0 = time.perf_counter()
    B, info = (fn(X, y, XTy, B0, k, l1, l2, sigma2, s=s) if s is not None
               else fn(X, y, XTy, B0, k, l1, l2, sigma2))
    sync()
    info['seconds'] = time.perf_counter() - t0
    info['solve_seconds'] = info['seconds'] - info.get('probe_seconds', 0.0)
    if DEV == 'cuda':
        info['peak_total_gib'] = gib(torch.cuda.max_memory_allocated())
        info['peak_extra_gib'] = gib(torch.cuda.max_memory_allocated() - base)
    return B, info
