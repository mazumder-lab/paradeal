"""Print the Section 4.2 table (Table 4) from the sweeps written by bench_sweep.py and draw
results/ds_sweep.png.

Reads (whatever exists):
    results/sweep_axis7_p10000.json      Table 4
    results/sweep_axis5_p20000.json      repeated sweep on a second grid
Use --quick to read the *_quick.json files, or pass --sweep paths.

s follows the convention of Table 4 (fraction still running when a resize fires); the package
option is shrink_fraction = 1 - s.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, 'results')

def load(p):
    return json.load(open(p)) if p and os.path.exists(p) else None


def simulate_rows(iters_of, s, n_min):
    """Row-iterations of the benchmark kernel's trigger, replayed on given retirement times."""
    C = len(iters_of)
    cnt = [0] * (max(iters_of) + 2)
    for t in iters_of:
        cnt[t] += 1
    rows, a_c, a, done = C, C, C, 0
    for it in range(1, max(iters_of) + 1):
        done += rows
        a -= cnt[it]
        if a == 0:
            break
        if s and a <= s * a_c and a >= n_min and a < a_c:
            rows = a_c = a
    return done


def label_s(label):
    return 'flag' if label == 'flag' else ('1 (guarded)' if label == 's=1' else label[2:])


def sweep_table(d):
    arms, meta = d['arms'], d['meta']
    C, n_min = meta['C'], meta['n_min']
    base = arms['flag']['median']
    floor = min(v['rows_done'] for v in arms.values())
    floor_src = 'min over arms'
    if 's=1' not in arms and d.get('convergence', {}).get('flag_iters_of'):
        floor = min(floor, simulate_rows(d['convergence']['flag_iters_of'], 1.0, n_min))
        floor_src = 's=1 (guarded) replayed on the flag retirement times'
    print(f'Dynamic Shrinking: prod C = {C:,}, n = {meta["n"]:,}, p = {meta["p"]:,}, '
          f'{meta.get("gpu")}, median of {meta.get("reps")}   (excess floor: {floor_src})')
    hdr = (f'{"s":>12} | {"wall (s)":>9} | {"spread":>6} | {"speedup":>7} | {"gathers":>7} | '
           f'{"pred.":>5} | {"row-iters":>9} | {"excess":>6} | {"gather (s)":>10} | {"% run":>5}')
    print(hdr)
    print('-' * len(hdr))
    rows = []
    for label, v in arms.items():
        tot = v['arith_ms'] + v['gather_ms']
        pred = v.get('pred_gathers')
        line = (f'{label_s(label):>12} | {v["median"]:>9.3f} | {v["spread_pct"]:>5.1f}% | '
                f'{base / v["median"]:>6.2f}x | {v["n_gathers"]:>7d} | '
                f'{"--" if not pred else str(round(pred)):>5} | {v["rows_done"] / 1e6:>8.1f}M | '
                f'{100 * (v["rows_done"] - floor) / floor:>5.0f}% | {v["gather_ms"] / 1000:>10.3f} | '
                f'{100 * v["gather_ms"] / tot:>4.1f}%')
        print(line)
        rows.append(dict(s=label, wall_s=v['median'], speedup=base / v['median'], gathers=v['n_gathers']))
    full_iter_ms = (d.get('timing', {}).get('full_iter_ms') or meta.get('full_iter_ms')
                    or arms['flag']['arith_ms'] / arms['flag']['n_iters'])
    firsts = [v['gather_each_ms'][0] for v in arms.values() if v.get('gather_each_ms')]
    if firsts:
        m = sum(firsts) / len(firsts)
        print(f'first resize: {m:.3f} ms on average over {len(firsts)} shrink factors, one full-width '
              f'iteration {full_iter_ms:.1f} ms -> ratio {m / full_iter_ms:.3f}')
    ranked = sorted((v['median'], l) for l, v in arms.items() if l != 'flag')
    if ranked:
        print(f'fastest: {label_s(ranked[0][1])} at {ranked[0][0]:.3f} s ({base / ranked[0][0]:.2f}x over flag)')
    cv = d.get('convergence')
    if cv:
        print(f'iterations to tolerance: fastest {cv["it_min"]}, median {cv["it_median"]}, '
              f'90% {cv["it_p90"]}, slowest {cv["it_max"]} (ratio {cv["it_max"] / cv["it_min"]:.0f}); '
              f'{cv["n_converged"]}/{C} converged')
    corr = d.get('correctness', {})
    if corr:
        ne = {l: c['supp_ne'] for l, c in corr.items()}
        mx = max(ne.values())
        print(f'support differs from flag: {min(ne.values())} to {mx} configurations '
              f'(max {100 * mx / C:.3f}%)  ' + ', '.join(f'{label_s(l)}: {n}' for l, n in ne.items()))
    print()
    return rows, full_iter_ms


def figure(sweeps, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'font.family': 'serif', 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    styles = [('#1f4e9c', 'o', '-'), ('#c4572a', 's', '--')]
    for (name, d), (col, mk, ls) in zip(sweeps, styles):
        arms = d['arms']
        base = arms['flag']['median']
        pts = sorted((v['s'], base / v['median'], 100 * v['gather_ms'] / (v['arith_ms'] + v['gather_ms']))
                     for l, v in arms.items() if l != 'flag')
        xs = [p[0] for p in pts]
        ax[0].plot(xs, [p[1] for p in pts], color=col, marker=mk, ls=ls, lw=1.5, ms=4, label=name)
        ax[1].plot(xs, [p[2] for p in pts], color=col, marker=mk, ls=ls, lw=1.5, ms=4, label=name)
    ax[0].axhline(1.0, color='0.6', lw=0.8)
    ax[0].text(0.02, 1.15, 'flag approach', fontsize=7, color='0.4', transform=ax[0].get_yaxis_transform())
    ax[0].set_ylim(bottom=0)
    ax[0].set_ylabel('speedup over flag approach')
    ax[1].set_ylabel('share of GPU time in gathers (%)')
    for a in ax:
        a.set_xlabel('shrink factor $s$')
        a.grid(axis='y', color='0.9', lw=0.6)
    ax[0].legend(frameon=False, fontsize=7, loc='lower right')
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches='tight')
    print(f'wrote {path}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--sweep', nargs='*', default=None, help='sweep JSON files (default: results/)')
    ap.add_argument('--no-figure', action='store_true')
    args = ap.parse_args()
    q = '_quick' if args.quick else ''
    paths = args.sweep if args.sweep is not None else (
        [os.path.join(RES, f'sweep_axis5_p3000{q}.json')] if args.quick else
        [os.path.join(RES, 'sweep_axis7_p10000.json'), os.path.join(RES, 'sweep_axis5_p20000.json')])
    sweeps = []
    for p in paths:
        d = load(p)
        if d is None:
            print(f'(missing {p})')
            continue
        meta = d['meta']
        print(f'== {os.path.basename(p)}')
        sweep_table(d)
        sweeps.append((f'$\\prod C$ = {meta["C"]:,}, $p$ = {meta["p"]:,}', d))
    if sweeps and not args.no_figure:
        figure(sweeps, os.path.join(RES, f'ds_sweep{q}.png'))


if __name__ == '__main__':
    main()
