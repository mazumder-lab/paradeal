"""Section 4.4, Table 6 and Figure 4: active set against full-width support selection,
parallel over the five starting points.

The benchmark follows the implementation used for the paper; the kernels are in
``as_common.py``. Each test case is one (p, k, |A| = m k), solved for the five starting points
at once, with and without the active set. Both arms use the Flag Approach. For every seed:
build the instance, then for each k run the arm without the active set once and the active set
arm once per multiplier m. Value modification (untimed) is run on each returned support to
compare objectives. The paper reports, per (p, k, m), the median over seeds 0, 1, 2 of each
time, of the update count and of the mean (over starting points) objective difference;
speedups are ratios of those medians.

Runs behind Table 6 (one GPU each):
    --p 100000                      (k = 10, 50, 100; m in {2,3,4,5,8,10,15}; seeds 0-2)
    --p 300000  and  --p 300000  --k 250 500
    --p 1000000 and  --p 1000000 --k 250 500

Usage (repository root):
    python experiments/sec4_4_active_set/as_benchmark.py --p 100000
    python experiments/sec4_4_active_set/as_benchmark.py --quick
"""

import argparse
import json
import os
import time

import torch

import as_common as A

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--p', type=int, default=None)
    ap.add_argument('--n', type=int, default=A.N)
    ap.add_argument('--seeds', type=int, nargs='*', default=A.SEEDS)
    ap.add_argument('--k', type=int, nargs='*', default=None, help='default 10 50 100')
    ap.add_argument('--a-mults', type=int, nargs='*', default=None,
                    help='|A| = m k; default 2 3 4 5 8 10 15')
    ap.add_argument('--l1-count', type=int, default=1,
                    help='number of lambda_1 values; prod C = 5 * this')
    ap.add_argument('--quick', action='store_true',
                    help='smoke test: n=200, p=5000, k 5 10, m 2 5, seed 0')
    ap.add_argument('--out', default=None,
                    help='default results/as_p<p>[_k...][_l1-<count>][_quick].json')
    args = ap.parse_args()
    if args.quick:
        args.n, args.p = 200, args.p or 5000
        args.k = args.k or [5, 10]
        args.a_mults = args.a_mults or [2, 5]
        args.seeds = [0]
    if args.p is None:
        ap.error('--p is required (or --quick)')
    k_vals = args.k if args.k else A.K_VALS
    a_mults = args.a_mults if args.a_mults else A.A_MULTS
    if args.out is None:
        tag = f'as_p{args.p}'
        if args.k:
            tag += '_k' + '-'.join(map(str, args.k))
        if args.a_mults:
            tag += '_m' + '-'.join(map(str, args.a_mults))
        if args.l1_count != 1:
            tag += f'_l1-{args.l1_count}'
        if args.seeds != A.SEEDS:
            tag += '_s' + '-'.join(map(str, args.seeds))
        if args.quick:
            tag += '_quick'
        args.out = os.path.join(HERE, 'results', tag + '.json')
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    records = []
    for seed in args.seeds:
        X, y, XTy, _ = A.build_data(args.p, 0.0, seed, n=args.n)
        A.sync(); t = time.perf_counter()
        sigma2 = A.sigma2_of(X)
        A.sync(); t_sigma = time.perf_counter() - t
        lam_max = float(2.0 * XTy.abs().max())
        l2 = A.L2_FRAC * sigma2
        starts = A.starting_points(args.p, seed)
        if args.l1_count == 1:
            l1_vals = torch.tensor([A.L1_FRAC * lam_max], device=A.DEV)
        else:                       # log-spaced fractions of lambda_max, as in Section 4.3
            l1_vals = lam_max * torch.logspace(-4, -1, args.l1_count, device=A.DEV)
        # configurations are the cross product of lambda_1 and the five starting points
        B0 = starts.repeat(args.l1_count, 1)
        l1 = l1_vals.repeat_interleave(A.C_BETA)
        l1_scalars = [float(v) for v in l1]
        meta = dict(p=args.p, n=args.n, seed=seed, sigma2=sigma2, sigma2_seconds=t_sigma,
                    l1_min=float(l1.min()), l1_max=float(l1.max()), l2=l2, k_true=A.K_TRUE,
                    snr=A.SNR, C_beta=A.C_BETA, C_l1=args.l1_count,
                    C=int(B0.shape[0]), inits=A.INIT_NAMES, quick=args.quick,
                    torch=torch.__version__)
        if A.DEV == 'cuda':
            meta['gpu'] = torch.cuda.get_device_name(0)
        print('instance', {q: (round(v, 6) if isinstance(v, float) else v)
                           for q, v in meta.items() if q != 'inits'}, flush=True)

        yy = float((y * y).sum())
        for k in k_vals:
            B_b, info_b = A.timed(A.run_baseline_parallel, X, y, XTy, B0, k, l1, l2, sigma2)
            objs_b, rss_b, supp_b = [], [], []
            for c in range(B_b.shape[0]):
                _, ob, rb = A.value_modification(X, y, B_b[c], l1_scalars[c], l2)
                objs_b.append(ob)
                rss_b.append(rb)
                supp_b.append(set((B_b[c] != 0).nonzero().squeeze(1).tolist()))
            info_b.update(meta, k=k, arm='baseline', s=None, objectives=objs_b,
                          train_rss=rss_b, train_rel=[(r / yy) ** 0.5 for r in rss_b],
                          supports=[sorted(S) for S in supp_b])
            records.append(info_b)
            print('  ', {q: info_b.get(q) for q in ['k', 'arm', 'seconds', 'full_updates',
                                                    'per_cfg_updates', 'eta_mult',
                                                    'peak_extra_gib']}, flush=True)
            for m in a_mults:
                s = m * k
                if s >= args.p:
                    continue
                B_a, info_a = A.timed(A.run_active_set_parallel, X, y, XTy, B0, k, l1, l2,
                                      sigma2, s=s)
                objs_a, rss_a, overlaps, supp_a = [], [], [], []
                for c in range(B_a.shape[0]):
                    _, oa, ra = A.value_modification(X, y, B_a[c], l1_scalars[c], l2)
                    objs_a.append(oa)
                    rss_a.append(ra)
                    S_a = set((B_a[c] != 0).nonzero().squeeze(1).tolist())
                    supp_a.append(sorted(S_a))
                    overlaps.append(len(S_a & supp_b[c]) / max(len(supp_b[c]), 1))
                info_a.update(meta, k=k, arm='active', s=s, a_mult=m, objectives=objs_a,
                              train_rss=rss_a, train_rel=[(r / yy) ** 0.5 for r in rss_a],
                              train_rel_diff=[(a - b) / b for a, b in zip(rss_a, rss_b)],
                              support_overlap=overlaps, supports=supp_a,
                              speedup=info_b['seconds'] / info_a['seconds'],
                              obj_rel_diff=[(a - b) / abs(b)
                                            for a, b in zip(objs_a, objs_b)])
                records.append(info_a)
                print('  ', {q: info_a.get(q) for q in ['k', 'arm', 's', 'seconds',
                                                        'speedup', 'full_updates', 'rounds',
                                                        'inner_updates', 'peak_extra_gib']},
                      flush=True)
        del X, y, XTy, B0
        if A.DEV == 'cuda':
            torch.cuda.empty_cache()

    with open(args.out, 'w') as fh:
        json.dump(records, fh)
    print('wrote', args.out)
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
