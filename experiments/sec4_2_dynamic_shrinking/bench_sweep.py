"""Section 4.2: shrink-factor sweep, Dynamic Shrinking against the Flag Approach.

Runs the setting of Table 4 (7 values per axis, prod C = 16,807, n = 1,000, p = 10,000) and
the repeated sweep (5 values per axis, prod C = 3,125, p = 20,000), including the cost of each
resize relative to one full-width iteration.

The problem construction, the iteration P, the test T, tolerances, grids, seeds, and the timing
protocol (one untimed calibration flag run as the warm-up, then `reps` timed runs per arm and
one additional profiled run with CUDA events) follow the implementation used for the paper.
s follows the convention of Table 4 (fraction still running when a resize fires); see
ds_kernel.py.

Usage
    python bench_sweep.py --axis 7 --n 1000 --p 10000              # Table 4 (~1 h on L40S)
    python bench_sweep.py --axis 5 --n 1000 --p 20000              # repeated sweep (~40 min)
    python bench_sweep.py --axis 7 --n 1000 --p 10000 --arms flag,0.99,1   # subset (~30 min)
    python bench_sweep.py --quick                                  # smoke test (~1-2 min)
"""
import argparse
import json
import math
import os
import time

import torch

from ds_kernel import dynamic_shrinking, standardize, check_standardized

HERE = os.path.dirname(os.path.abspath(__file__))

S_VALS = [0.25, 0.40, 0.50, 0.60, 0.75, 0.90, 0.95, 0.99, 1.0]   # 1.0 = "1 (guarded)"
N_MIN = 100
TOL = 1e-4
MAX_ITERS = 10000
SNR = 5.0
SEED = 0

# scale-free grids, 7 values and 5 values per axis, as in the paper
GRIDS = {
    7: dict(k=[0.001, 0.0025, 0.005, 0.01, 0.02, 0.035, 0.05],
            l1=[0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5],
            l2=[0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5],
            eta=[0.02, 0.05, 0.12, 0.25, 0.45, 0.70, 0.90]),
    5: dict(k=[0.001, 0.0025, 0.005, 0.015, 0.05],
            l1=[0.0, 1e-3, 1e-2, 0.05, 0.3],
            l2=[0.0, 1e-3, 1e-2, 0.05, 0.3],
            eta=[0.02, 0.08, 0.25, 0.55, 0.90]),
}

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.backends.cuda.matmul.allow_tf32 = False      # the torch default; fp32 as in the paper
torch.backends.cudnn.allow_tf32 = False


def sync():
    if DEV == 'cuda':
        torch.cuda.synchronize()


def gib(x):
    return x / 2 ** 30


def peak_gib():
    return gib(torch.cuda.max_memory_allocated()) if DEV == 'cuda' else float('nan')


def total_gib():
    return gib(torch.cuda.get_device_properties(0).total_memory) if DEV == 'cuda' else float('nan')


def power_method(X, iters=200, tol=1e-10):
    """sigma_max^2(X) by matrix-free power iteration. Never forms X^T X."""
    g = torch.Generator(device=X.device).manual_seed(SEED)
    v = torch.randn(X.shape[1], device=X.device, dtype=X.dtype, generator=g)
    v = v / v.norm()
    for _ in range(iters):
        w = X.T @ (X @ v)
        nw = w.norm()
        if float(nw) == 0.0:
            return 0.0
        vn = w / nw
        if float((vn - v).norm()) < tol:
            v = vn
            break
        v = vn
    return float(v @ (X.T @ (X @ v)))


def build(n, p, m, axis, seed=SEED):
    """Design, configurations and the scales everything is specified against."""
    grid = GRIDS[axis]
    g = torch.Generator().manual_seed(seed)
    X = standardize(torch.randn(n, p, generator=g)).to(DEV)
    assert check_standardized(X), 'X is not standardized'

    k_true = max(5, int(round(0.005 * p)))
    beta_true = torch.zeros(p, m)
    beta_true[torch.randperm(p, generator=g)[:k_true]] = torch.randn(k_true, m, generator=g)
    beta_true = beta_true.to(DEV)
    signal = X @ beta_true
    noise = torch.randn(n, m, generator=g).to(DEV)
    noise = noise * (signal.std() / (SNR * noise.std()))
    Y = signal + noise
    XTY = X.T @ Y

    sigma2 = power_method(X)
    bound = 1.0 / sigma2
    lam_max = float(2.0 * XTY.abs().max())

    k_vals = sorted({max(5, int(round(f * p))) for f in grid['k']})
    while len(k_vals) < axis:
        k_vals.append(k_vals[-1] + 1)
    k_vals = k_vals[:axis]

    idx = torch.cartesian_prod(*[torch.arange(axis) for _ in range(5)]).to(DEV)
    ks = torch.tensor(k_vals, device=DEV)[idx[:, 0]]
    l1s = (lam_max * torch.tensor(grid['l1'], device=DEV))[idx[:, 1]]
    l2s = (sigma2 * torch.tensor(grid['l2'], device=DEV))[idx[:, 2]]
    etas = (bound * torch.tensor(grid['eta'], device=DEV))[idx[:, 3]]

    inits = 0.1 * torch.randn(axis, p, m, generator=g).to(DEV)
    B0 = inits[idx[:, 4]].contiguous()
    del inits

    H = dict(etas=etas, l1s=l1s, l2s=l2s, ks=ks)
    info = dict(sigma2=sigma2, bound=bound, lam_max=lam_max, k_true=k_true,
                k_vals=k_vals, n=n, p=p, m=m, axis=axis, C=B0.shape[0])
    return X, Y, XTY, B0, H, info


def make_ops(X, XTY, k_max, tol=TOL):
    def P(B, H, tuple_form):
        C_, p_, m_ = B.shape
        e = H['etas'].view(-1, 1, 1)
        cols = B.permute(1, 0, 2).reshape(p_, C_ * m_)
        prod = (X.T @ (X @ cols)).reshape(p_, C_, m_)          # X^T(X beta), no Gram
        grad = (2.0 * (prod - XTY.view(p_, 1, m_))).permute(1, 0, 2)
        V = B - e * grad
        V = torch.sign(V) * torch.clamp(
            (V.abs() - e * H['l1s'].view(-1, 1, 1))
            / (1.0 + 2.0 * e * H['l2s'].view(-1, 1, 1)), min=0)
        flat = V.reshape(C_, p_ * m_)
        vals, pos = flat.abs().topk(k_max, dim=1)
        keep = torch.arange(k_max, device=B.device).unsqueeze(0) < H['ks'].unsqueeze(1)
        out = torch.zeros_like(flat)
        out.scatter_(1, pos, torch.where(keep, flat.gather(1, pos), torch.zeros_like(vals)))
        return out.view(C_, p_, m_)

    def T(B_old, B_new, H):
        d = (B_new - B_old).flatten(1).norm(dim=1)
        base = B_old.flatten(1).norm(dim=1).clamp_min(1e-12)
        return (d <= tol * base) & torch.isfinite(B_new).flatten(1).all(dim=1)

    return P, T


def label_of(s):
    return 'flag' if s is None else f's={s:g}'


def parse_arms(text):
    if text == 'all':
        return [None] + S_VALS
    out = []
    for t in text.split(','):
        t = t.strip()
        out.append(None if t == 'flag' else float(t))
    if None not in out:
        out = [None] + out          # the flag arm is the baseline of every column
    return out


def run_arm(B0, H, P, T, s, reps, n_min, max_iters):
    skip = True                      # the guard only matters at s = 1 ("1 (guarded)")
    times = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter()
        dynamic_shrinking(B0, dict(H), P, T, s=s, n_min=n_min, max_iters=max_iters,
                          skip_noop=skip)
        sync(); times.append(time.perf_counter() - t0)
    med = sorted(times)[len(times) // 2]
    if DEV == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    B_F, info = dynamic_shrinking(B0, dict(H), P, T, s=s, n_min=n_min, max_iters=max_iters,
                                  record=True, profile=True, skip_noop=skip)
    sync()
    return times, med, B_F, info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--axis', type=int, default=7, choices=sorted(GRIDS))
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--p', type=int, default=10000)
    ap.add_argument('--m', type=int, default=1)
    ap.add_argument('--arms', default='all',
                    help="'all' or comma list of s values in the convention of Table 4, e.g. flag,0.99,1")
    ap.add_argument('--reps', type=int, default=3, help='timed repetitions per arm (paper: 3)')
    ap.add_argument('--max-iters', type=int, default=MAX_ITERS)
    ap.add_argument('--n-min', type=int, default=N_MIN)
    ap.add_argument('--quick', action='store_true',
                    help='smoke test: axis 5, n=300, p=3000, 1 rep, cap 3000')
    ap.add_argument('--out', default=None, help='default results/sweep_axis{axis}_p{p}[ _quick].json')
    args = ap.parse_args()
    if args.quick:
        args.axis, args.n, args.p, args.reps, args.max_iters = 5, 300, 3000, 1, 3000
    tag = '_quick' if args.quick else ''
    out_path = args.out or os.path.join(HERE, 'results', f'sweep_axis{args.axis}_p{args.p}{tag}.json')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    t_start = time.perf_counter()
    print(f'device: {DEV}', flush=True)
    if DEV == 'cuda':
        print(f'gpu: {torch.cuda.get_device_name(0)}  |  {total_gib():.2f} GiB total', flush=True)
    print(f'torch {torch.__version__}  tf32 {torch.backends.cuda.matmul.allow_tf32}\n', flush=True)

    X, Y, XTY, B0, H, meta = build(args.n, args.p, args.m, args.axis)
    C = meta['C']
    P, T = make_ops(X, XTY, max(meta['k_vals']))
    print(f'{C} configurations = {args.axis}^5 (k x l1 x l2 x eta x beta_0)', flush=True)
    print(f'n = {args.n}, p = {args.p}, m = {args.m}, k_true = {meta["k_true"]}, k in {meta["k_vals"]}',
          flush=True)
    print(f'sigma_max^2 = {meta["sigma2"]:.4g}, 1/sigma^2 = {meta["bound"]:.4g}, '
          f'lambda_max = {meta["lam_max"]:.4g}', flush=True)
    print(f'tol = {TOL}, cap = {args.max_iters}, n_min = {args.n_min}, '
          f'B = {B0.numel() * 4 / 2 ** 30:.2f} GiB fp32\n', flush=True)

    # calibration flag run: untimed, serves as the warm-up
    sync(); t0 = time.perf_counter()
    _, i_probe = dynamic_shrinking(B0, dict(H), P, T, s=None, max_iters=args.max_iters)
    sync(); t_cal = time.perf_counter() - t0
    print(f'calibration flag run: {t_cal:.1f} s, {i_probe["n_iters"]} iterations, '
          f'{int(i_probe["converged"].sum())}/{C} converged', flush=True)
    del i_probe

    arms = parse_arms(args.arms)
    out, keep = {}, {}

    def dump(extra=None):
        d = dict(meta={**meta, 'tol': TOL, 'max_iters': args.max_iters, 'n_min': args.n_min,
                       'reps': args.reps, 'device': DEV, 'quick': args.quick,
                       'gpu': torch.cuda.get_device_name(0) if DEV == 'cuda' else None,
                       'gpu_total_gib': total_gib(), 'torch': torch.__version__,
                       'tf32': bool(torch.backends.cuda.matmul.allow_tf32),
                       'grids': GRIDS[args.axis], 's_vals': [a for a in arms if a is not None],
                       's_convention': 'fraction still running when a resize fires (a <= s*a_c); '
                                       'package shrink_fraction = 1 - s',
                       'calibration_flag_s': t_cal},
                 arms=out)
        if extra:
            d.update(extra)
        json.dump(d, open(out_path, 'w'), indent=1)

    for s in arms:
        label = label_of(s)
        times, med, B_F, info = run_arm(B0, H, P, T, s, args.reps, args.n_min, args.max_iters)
        g_ms = sum(t for t, _, _ in info.get('t_resize_ms', []))
        i_ms = sum(t for t, _ in info.get('t_iter_ms', []))
        rows_done = sum(r for _, _, r in info['trace'])
        pred = math.log(C / args.n_min) / math.log(1 / s) if (s and s < 1) else None
        out[label] = dict(s=s, times=times, median=med, lo=min(times), hi=max(times),
                          spread_pct=100 * (max(times) - min(times)) / med,
                          n_iters=info['n_iters'], n_gathers=info['n_shrinks'],
                          pred_gathers=pred, gather_ms=g_ms, arith_ms=i_ms,
                          rows_done=rows_done, peak_gib=peak_gib(),
                          gather_each_ms=[t for t, _, _ in info.get('t_resize_ms', [])],
                          trace=info['trace'][::max(1, len(info['trace']) // 200)])
        keep[label] = (B_F, info)
        print(f'  {label:8s}: {med:9.3f} s  [{min(times):.3f}, {max(times):.3f}]  '
              f'{info["n_shrinks"]:5d} gathers (pred {pred if pred is None else round(pred)})  '
              f'arith {i_ms / 1000:8.3f} + gather {g_ms / 1000:7.3f} s  peak {peak_gib():.2f} GiB',
              flush=True)
        dump()

    full_iter_ms = out['flag']['arith_ms'] / out['flag']['n_iters']
    io = keep['flag'][1]['iters_of']
    B_f, i_f = keep['flag']
    corr = {}
    for s in arms:
        if s is None:
            continue
        label = label_of(s)
        B_s, i_s = keep[label]
        fin = torch.isfinite(B_f).flatten(1).all(dim=1) & torch.isfinite(B_s).flatten(1).all(dim=1)
        supp_ne = int(((((B_s != 0) != (B_f != 0)).flatten(1).any(dim=1)) & fin).sum())
        it_ne = int((i_s['iters_of'] != i_f['iters_of']).sum())
        d = float((B_s[fin] - B_f[fin]).abs().max() / B_f[fin].abs().max().clamp_min(1e-12))
        corr[label] = dict(supp_ne=supp_ne, it_ne=it_ne, d_arms=d)
        print(f'  {label:8s} vs flag: support differs {supp_ne}/{C}, retirement iter differs '
              f'{it_ne}/{C}, max rel value diff {d:.3e}', flush=True)
    iof = io.float()
    conv = dict(n_converged=int(i_f['converged'].sum()), it_min=int(iof.min()),
                it_median=int(iof.median()), it_mean=float(iof.mean()),
                it_p90=int(iof.quantile(0.9)), it_max=int(iof.max()),
                flag_iters_of=io.cpu().tolist())
    dump(dict(correctness=corr, convergence=conv,
              timing=dict(full_iter_ms=full_iter_ms, wall_total_s=time.perf_counter() - t_start)))
    print(f'\none full-width iteration: {full_iter_ms:.3f} ms')
    print(f'iterations to tolerance: min {conv["it_min"]}, median {conv["it_median"]}, '
          f'p90 {conv["it_p90"]}, max {conv["it_max"]}')
    print(f'\nwrote {out_path}  (total {time.perf_counter() - t_start:.0f} s)')
    print('table: python make_table.py')


if __name__ == '__main__':
    main()
