"""Section 4.3, Table 5: the three methods for the Computation-Memory Tradeoff Problem.

This benchmark follows the implementation used for the paper's Table 5. The table times three
specific standalone value-modification kernels (one ``torch.func.vmap``-batched proximal
gradient step per method, run for exactly 500 iterations), so the kernels are implemented
directly here rather than routed through ``paradeal.fit`` (whose ``memory_strategy`` option
offers the same three methods).

    resize    Resizing to Candidate Set: gather each configuration's k_max columns of X into
              a (C x n x k_max) tensor and iterate on length-k_max betas, with an overlay
              Omega of shape (C x k_max) marking the valid slots when C_k > 1.
    maintain  Maintaining Length p: iterate on length-p betas, projecting with a
              (C x p) binary overlay O_S after every step.
    union     Union Method: restrict X and all betas once to the union U of the
              candidate sets, then proceed as in Maintaining Length p on length-|U| betas.

Two setups, as in the paper:
    A: n=1000, p=10000, k=100,               C_l1 = C_l2 = 100, C_beta = 5, prod C = 50000
    B: n=1000, p=10000, k={10,20,30,50,100}, C_l1 = C_l2 = 5,   C_beta = 5, prod C = 625

Protocol (as in Section 4.3)
----------------------------
* Support selection (untimed) runs in parallel over all configurations until each
  configuration's support is unchanged by one update (Algorithm 1); a configuration whose
  support has stabilized is frozen (Flag Approach). Its output is the common start point.
* The candidate set of a configuration is its k_c largest-magnitude coordinates, computed
  once and shared, so all three methods solve exactly the same restricted problem.
* Value modification (lambda_1 != 0) is the proximal gradient update, run for exactly 500
  iterations (tolerance 0), eta = 0.9 * 2 / L_D with L_D = 2(sigma_max^2(X) + lambda_2).
* fp32, TF32 off, X^T(X beta) gradients. One untimed warm-up, then 3 trials; medians.
  Peak memory = torch.cuda.max_memory_allocated over the method's run minus what was
  allocated before it (X, y, support-selection output, hyperparameter lists).
* "SNR 25" in the paper is the variance ratio ||X b*||^2 / ||eps||^2 (up to the sample-std
  convention); the code scales the noise so that std(signal) / std(noise) = 5.

Usage (from the repository root):
    python experiments/sec4_3_memory_tradeoff/cmtp_benchmark.py --setup A
    python experiments/sec4_3_memory_tradeoff/cmtp_benchmark.py --setup B
    python experiments/sec4_3_memory_tradeoff/cmtp_benchmark.py --setup A --quick
"""

import argparse
import json
import os
import statistics
import time

import numpy as np
import torch
from torch.func import vmap

torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

HERE = os.path.dirname(os.path.abspath(__file__))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
SEED = 0
SNR = 5.0               # std ratio; = 25 as a variance ratio (the paper's "SNR of 25")
K_TRUE = 50
ETA_FRAC = 0.9          # eta = 0.9 * (2 / L0), L0 = 2(sigma^2 + lambda_2)
SS_MAX_ITERS = 1000     # M_SS
VM_ITERS = 500
TRIALS = 3

SETUPS = {
    'A': dict(n=1000, p=10000, k=[100], C_l1=100, C_l2=100),
    'B': dict(n=1000, p=10000, k=[10, 20, 30, 50, 100], C_l1=5, C_l2=5),
}
# --quick: same code paths, small sizes (a few seconds on a GPU, under a minute on a CPU)
QUICK = {
    'A': dict(n=200, p=2000, k=[20], C_l1=10, C_l2=10),
    'B': dict(n=200, p=2000, k=[5, 10, 20], C_l1=3, C_l2=3),
}


def sync():
    if DEV == 'cuda':
        torch.cuda.synchronize()


def gib(x):
    return x / 2 ** 30


def standardize(X, eps=1e-12):
    """Mean 0, population std 1 per column."""
    mu = X.mean(dim=0, keepdim=True)
    sd = X.std(dim=0, keepdim=True, unbiased=False)
    return (X - mu) / sd.clamp_min(eps)


def check_standardized(X, tol=1e-4):
    mu, sd = X.mean(dim=0), X.std(dim=0, unbiased=False)
    return bool(mu.abs().max() < tol and (sd - 1).abs().max() < tol)


def power_method(X, iters=500, tol=1e-10):
    """sigma_max^2(X) by matrix-free power iteration. Never forms X^T X."""
    g = torch.Generator(device=X.device).manual_seed(SEED)
    v = torch.randn(X.shape[1], device=X.device, dtype=X.dtype, generator=g)
    v = v / v.norm()
    for _ in range(iters):
        w = X.T @ (X @ v)
        vn = w / w.norm()
        if float((vn - v).norm()) < tol:
            v = vn
            break
        v = vn
    return float(v @ (X.T @ (X @ v)))


# --------------------------------------------------------------------------------------
# problem
# --------------------------------------------------------------------------------------

def build(setup, quick=False, n=None, p=None, init='five'):
    cfg = dict((QUICK if quick else SETUPS)[setup])
    if n is not None:
        cfg['n'] = n
    if p is not None:
        cfg['p'] = p
    n, p = cfg['n'], cfg['p']
    g = torch.Generator().manual_seed(SEED)          # CPU generator: device-independent data
    X = standardize(torch.randn(n, p, generator=g))
    assert check_standardized(X), 'X is not standardized'
    X = X.to(DEV)

    beta_true = torch.zeros(p)
    beta_true[torch.randperm(p, generator=g)[:K_TRUE]] = torch.randn(K_TRUE, generator=g)
    beta_true = beta_true.to(DEV)
    signal = X @ beta_true
    noise = torch.randn(n, generator=g).to(DEV)
    noise = noise * (signal.std() / (SNR * noise.std()))
    y = signal + noise

    sigma2 = power_method(X)
    lam_max = float(2.0 * (X.T @ y).abs().max())    # the l1 at which beta = 0

    # scale-free grids: l1 as a fraction of lam_max, l2 as a fraction of sigma^2
    l1_grid = lam_max * torch.logspace(-4, -1, cfg['C_l1'], dtype=torch.float64)
    l2_grid = sigma2 * torch.logspace(-4, 0, cfg['C_l2'], dtype=torch.float64)
    k_grid = torch.tensor(cfg['k'])

    # starting points: 'five' is the Section 4.1 set {0s, 1s, -1s, N(0,1), U(-1,1)}
    if init == 'five':
        inits = torch.stack([torch.zeros(p), torch.ones(p), -torch.ones(p),
                             torch.randn(p, generator=g),
                             2.0 * torch.rand(p, generator=g) - 1.0])
    elif init == 'zero':
        inits = torch.zeros(1, p)
    else:
        inits = 0.1 * torch.randn(1, p, generator=g)

    # k outermost, then l1, then l2, then beta_0 (eta is a singleton)
    idx = torch.cartesian_prod(torch.arange(len(k_grid)), torch.arange(cfg['C_l1']),
                               torch.arange(cfg['C_l2']), torch.arange(inits.shape[0]))
    ks = k_grid[idx[:, 0]].to(DEV)
    l1s = l1_grid[idx[:, 1]].float().to(DEV)
    l2s = l2_grid[idx[:, 2]].float().to(DEV)
    etas = ETA_FRAC * 2.0 / (2.0 * (sigma2 + l2s))  # 0.9 of the stable bound 2/L0

    H = dict(ks=ks, l1s=l1s, l2s=l2s, etas=etas, inits=inits.to(DEV),
             b_idx=idx[:, 3].to(DEV))
    info = dict(setup=setup, quick=quick, n=n, p=p, C=int(idx.shape[0]), k_vals=cfg['k'],
                C_l1=cfg['C_l1'], C_l2=cfg['C_l2'], sigma2=sigma2, lam_max=lam_max,
                k_true=K_TRUE, snr_std_ratio=SNR, eta_frac=ETA_FRAC,
                l1_frac_range=[1e-4, 1e-1], l2_frac_range=[1e-4, 1.0], init=init,
                C_beta=int(inits.shape[0]), device=DEV)
    return X, y, H, info


# --------------------------------------------------------------------------------------
# single-instance steps, batched with vmap
# --------------------------------------------------------------------------------------

def soft(v, t):
    return torch.sign(v) * torch.clamp(v.abs() - t, min=0.0)


def make_prox_step(X, y, overlay_dim=0):
    """One proximal gradient step on a single beta with a shared (static) X and y.

    The same function serves Maintaining Length p (X full) and the Union Method (X = X_U):
    beta, the projection overlay and the hyperparameters are per-configuration.
    """
    def step(beta, overlay, eta, l1, l2):
        r = X @ beta - y
        grad = 2.0 * (X.T @ r) + 2.0 * l2 * beta
        return overlay * soft(beta - eta * grad, eta * l1)
    return vmap(step, in_dims=(0, overlay_dim, 0, 0, 0))


def make_resize_step(y):
    """Resizing to Candidate Set: X_K is a per-configuration (n x k_max) operand."""
    def step(XK, beta, omega, eta, l1, l2):
        r = XK @ beta - y
        grad = 2.0 * (XK.T @ r) + 2.0 * l2 * beta
        return omega * soft(beta - eta * grad, eta * l1)
    return vmap(step, in_dims=(0, 0, 0, 0, 0, 0))


def hard_threshold(V, ks, k_max):
    """Algorithm 4 (overlay approach), for a list of k per configuration."""
    vals, pos = V.abs().topk(k_max, dim=1)
    keep = torch.arange(k_max, device=V.device).unsqueeze(0) < ks.unsqueeze(1)
    out = torch.zeros_like(V)
    out.scatter_(1, pos, torch.where(keep, V.gather(1, pos), torch.zeros_like(vals)))
    return out


# --------------------------------------------------------------------------------------
# support selection (untimed common starting point)
# --------------------------------------------------------------------------------------

def support_selection(X, y, H):
    C, p = H['ks'].shape[0], X.shape[1]
    k_max = int(H['ks'].max())
    ones = torch.ones(p, device=DEV)                 # shared, so no projection
    grad_soft = make_prox_step(X, y, overlay_dim=None)   # GD + soft threshold
    B = H['inits'][H['b_idx']]                       # (C x p) starting points
    S_old = B != 0
    running = torch.ones(C, dtype=torch.bool, device=DEV)
    iters_to_stable = torch.full((C,), SS_MAX_ITERS, device=DEV)
    for it in range(1, SS_MAX_ITERS + 1):
        V = grad_soft(B, ones, H['etas'], H['l1s'], H['l2s'])
        B_new = hard_threshold(V, H['ks'], k_max)
        S_new = B_new != 0
        B = torch.where(running.unsqueeze(1), B_new, B)          # freeze stabilized rows
        stable = (S_new == S_old).all(dim=1) & running
        iters_to_stable = torch.where(stable, torch.full_like(iters_to_stable, it),
                                      iters_to_stable)
        running = running & ~stable
        S_old = torch.where(running.unsqueeze(1), S_new, S_old)
        if not bool(running.any()):
            break
    assert torch.isfinite(B).all()
    return B, dict(ss_iters_max=int(iters_to_stable.max()),
                   ss_iters_median=float(iters_to_stable.median()),
                   ss_iters_min=int(iters_to_stable.min()),
                   ss_all_stable=not bool(running.any()),
                   ss_hit_cap=int(running.sum()))


# --------------------------------------------------------------------------------------
# the three memory strategies: preprocessing, VM_ITERS iterations, elongation back to length p
# --------------------------------------------------------------------------------------

def valid_slots(B_w, J, H, k_max):
    """Slot j of configuration c is valid if j < k_c and the coefficient is nonzero.

    J lists each configuration's k_max largest-magnitude coordinates in descending order,
    so the nonzeros come first. A configuration with fewer than k_c nonzeros has its
    remaining slots pinned at zero, as for a smaller k.
    """
    in_k = torch.arange(k_max, device=DEV).unsqueeze(0) < H['ks'].unsqueeze(1)
    return in_k & (B_w.gather(1, J) != 0)


def run_maintain(X, y, B_w, J, H, k_max):
    t0 = time.perf_counter()
    C, p = B_w.shape
    omega = valid_slots(B_w, J, H, k_max)
    O = torch.zeros(C, p, device=DEV)
    O.scatter_(1, J, omega.float())                  # O_S: 1 on the candidate set
    B = B_w * O
    step = make_prox_step(X, y)
    sync(); t1 = time.perf_counter()
    for _ in range(VM_ITERS):
        B = step(B, O, H['etas'], H['l1s'], H['l2s'])
    sync(); t2 = time.perf_counter()
    return B, dict(pre=t1 - t0, iters=t2 - t1, post=0.0, width=p)


def run_union(X, y, B_w, J, H, k_max):
    t0 = time.perf_counter()
    C, p = B_w.shape
    omega = valid_slots(B_w, J, H, k_max)
    in_U = torch.zeros(p, dtype=torch.bool, device=DEV)
    in_U[J[omega]] = True                             # U = union of the supports
    U = in_U.nonzero().squeeze(1)
    pos = torch.full((p,), -1, dtype=torch.long, device=DEV)
    pos[U] = torch.arange(U.numel(), device=DEV)     # feature index -> slot in U
    O_U = torch.zeros(C, U.numel(), device=DEV)
    # O_S built at width |U|. Masked slots may hold features outside U (pos = -1); they
    # are sent to slot 0 with value 0 and *added*, so they cannot overwrite a real entry.
    O_U.scatter_add_(1, pos[J].clamp_min(0), omega.float())
    X_U = X[:, U].contiguous()
    B = B_w[:, U] * O_U
    step = make_prox_step(X_U, y)
    sync(); t1 = time.perf_counter()
    for _ in range(VM_ITERS):
        B = step(B, O_U, H['etas'], H['l1s'], H['l2s'])
    sync(); t2 = time.perf_counter()
    out = torch.zeros(C, p, device=DEV)
    out[:, U] = B                                     # elongate back to length p
    sync(); t3 = time.perf_counter()
    return out, dict(pre=t1 - t0, iters=t2 - t1, post=t3 - t2, width=int(U.numel()))


def run_resize(X, y, B_w, J, H, k_max):
    t0 = time.perf_counter()
    C, p = B_w.shape
    omega = valid_slots(B_w, J, H, k_max).float()     # Omega: valid slots
    XK = X.T[J].transpose(1, 2)                       # (C x n x k_max), one gather
    B = B_w.gather(1, J) * omega
    step = make_resize_step(y)
    sync(); t1 = time.perf_counter()
    for _ in range(VM_ITERS):
        B = step(XK, B, omega, H['etas'], H['l1s'], H['l2s'])
    sync(); t2 = time.perf_counter()
    out = torch.zeros(C, p, device=DEV)
    out.scatter_(1, J, B)                             # elongate back to length p
    sync(); t3 = time.perf_counter()
    return out, dict(pre=t1 - t0, iters=t2 - t1, post=t3 - t2, width=k_max)


METHODS = dict(resize=run_resize, maintain=run_maintain, union=run_union)


def measure(fn, X, y, B_w, J, H, k_max, trials=TRIALS):
    """One warm-up, then `trials` timed runs. Returns the last output and medians."""
    fn(X, y, B_w, J, H, k_max)
    runs = []
    out = None
    for _ in range(trials):
        out = None
        if DEV == 'cuda':
            torch.cuda.empty_cache()
            sync()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        out, t = fn(X, y, B_w, J, H, k_max)
        sync()
        if DEV == 'cuda':
            t['peak_total_gib'] = gib(torch.cuda.max_memory_allocated())
            t['peak_extra_gib'] = gib(torch.cuda.max_memory_allocated() - base)
        t['total'] = t['pre'] + t['iters'] + t['post']
        runs.append(t)
    med = {key: statistics.median(r[key] for r in runs) for key in runs[0]}
    med['trials'] = runs
    return out, med


def objective(X, y, B, H):
    R = B @ X.T - y.unsqueeze(0)
    rss = (R * R).sum(1)
    f = rss + H['l1s'] * B.abs().sum(1) + H['l2s'] * (B * B).sum(1)
    return rss, f


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--setup', choices=list(SETUPS), required=True)
    ap.add_argument('--quick', action='store_true', help='small smoke-test sizes')
    ap.add_argument('--n', type=int, default=None, help='override n')
    ap.add_argument('--p', type=int, default=None, help='override p')
    ap.add_argument('--init', choices=['five', 'zero', 'randn'], default='five',
                    help="starting points; the paper uses 'five'")
    ap.add_argument('--trials', type=int, default=TRIALS)
    ap.add_argument('--out', default=None,
                    help='JSON output (default results/cmtp_<setup>[_quick].json)')
    args = ap.parse_args()
    tag = f"cmtp_{args.setup}{'' if args.init == 'five' else '_' + args.init}" \
          f"{'_quick' if args.quick else ''}"
    out_json = args.out or os.path.join(HERE, 'results', tag + '.json')
    os.makedirs(os.path.dirname(out_json), exist_ok=True)

    X, y, H, info = build(args.setup, args.quick, args.n, args.p, args.init)
    if DEV == 'cuda':
        info['gpu'] = torch.cuda.get_device_name(0)
    info['torch'] = torch.__version__
    print(json.dumps(info, default=str), flush=True)

    sync(); t = time.perf_counter()
    B_w, ss = support_selection(X, y, H)
    sync(); ss['ss_seconds'] = time.perf_counter() - t
    info.update(ss)
    print('support selection:', ss, flush=True)

    k_max = int(H['ks'].max())
    _, J = B_w.abs().topk(k_max, dim=1)             # candidate sets, shared by all methods
    omega = valid_slots(B_w, J, H, k_max)
    supp = (B_w != 0).sum(1)
    info['support_size_below_k'] = int((supp < H['ks']).sum())
    in_U = torch.zeros(X.shape[1], dtype=torch.bool, device=DEV)
    in_U[J[omega]] = True
    info['U_size'] = int(in_U.sum())
    info['U_size_check'] = int((B_w != 0).any(0).sum())   # same union, computed directly
    sets = torch.where(omega, J, -1).sort(dim=1).values
    info['distinct_candidate_sets'] = int(torch.unique(sets, dim=0).shape[0])
    info['distinct_sets_per_beta0'] = [
        int(torch.unique(sets[H['b_idx'] == b], dim=0).shape[0])
        for b in range(H['inits'].shape[0])]
    info['U_size_per_beta0'] = [int((B_w[H['b_idx'] == b] != 0).any(0).sum())
                                for b in range(H['inits'].shape[0])]
    print('candidate sets:', {k: info[k] for k in ['U_size', 'U_size_check',
          'distinct_candidate_sets', 'distinct_sets_per_beta0', 'U_size_per_beta0',
          'support_size_below_k']}, flush=True)

    results, outs = {}, {}
    for name, fn in METHODS.items():
        out, med = measure(fn, X, y, B_w, J, H, k_max, args.trials)
        outs[name] = out
        results[name] = med
        print(name, {k: v for k, v in med.items() if k != 'trials'}, flush=True)

    # agreement between the three methods
    rss0, f0 = objective(X, y, outs['maintain'], H)
    _, f_start = objective(X, y, B_w, H)
    agree = {}
    names = list(METHODS)
    for i, a in enumerate(names):
        rss_a, f_a = objective(X, y, outs[a], H)
        for b in names[i + 1:]:
            rss_b, f_b = objective(X, y, outs[b], H)
            agree[f'{a}_vs_{b}'] = dict(
                max_abs_beta_diff=float((outs[a] - outs[b]).abs().max()),
                max_rel_rss_diff=float(((rss_a - rss_b).abs() / rss_b).max()),
                max_rel_obj_diff=float(((f_a - f_b).abs() / f_b).max()),
                support_mismatch=int(((outs[a] != 0) != (outs[b] != 0)).any(1).sum()))
    info['max_abs_beta'] = float(outs['maintain'].abs().max())
    info['vm_obj_reduction_median'] = float(((f_start - f0) / f_start).median())
    print('agreement:', agree, flush=True)

    # per-configuration objectives (fp32, as computed here)
    npz = out_json[:-5] + '_objectives.npz'
    np.savez_compressed(npz, **{m: objective(X, y, outs[m], H)[1].double().cpu().numpy()
                                for m in METHODS},
                        start=f_start.double().cpu().numpy(),
                        etas=H['etas'].double().cpu().numpy())
    with open(out_json, 'w') as fh:
        json.dump(dict(info=info, results=results, agreement=agree), fh, indent=1)
    print('wrote', out_json, 'and', npz)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
