"""Print Table 5 (Section 4.3) from results/.

Reads results/cmtp_A.json and results/cmtp_B.json (from cmtp_benchmark.py). Writes
results/table_cmtp.csv and results/table_cmtp.tex.

Usage: python experiments/sec4_3_memory_tradeoff/make_table.py [--quick]
"""
import argparse
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, 'results')
NAMES = {'resize': 'Resizing to Cand. Set', 'maintain': 'Maintaining Length p',
         'union': 'Union Method'}


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true', help='tabulate the --quick results')
    args = ap.parse_args()
    sfx = '_quick' if args.quick else ''
    rows, tex = [], []
    hdr = (f"{'setup':<28} {'method':<22} {'width':>6} {'preproc ms':>11} {'iters s':>9} "
           f"{'total s':>9} {'PM GiB':>8}")
    print(hdr)
    print('-' * len(hdr))
    for setup in ['A', 'B']:
        d = load(os.path.join(R, f'cmtp_{setup}{sfx}.json'))
        if d is None:
            print(f'{setup}: results/cmtp_{setup}{sfx}.json missing')
            continue
        for m in ['resize', 'maintain', 'union']:
            r = d['results'][m]
            pm = r.get('peak_extra_gib', float('nan'))
            lab = f"prod C = {d['info']['C']:,}, k = {d['info']['k_vals']}"
            print(f"{lab if m == 'resize' else '':<28} {NAMES[m]:<22} "
                  f"{r['width']:>6} {1e3 * r['pre']:>11.1f} {r['iters']:>9.3f} {r['total']:>9.3f} "
                  f"{pm:>8.3f}")
            row = dict(setup=setup, C=d['info']['C'], method=m, width=r['width'],
                       preproc_ms=1e3 * r['pre'], iters_s=r['iters'], total_s=r['total'],
                       peak_extra_gib=pm)
            rows.append(row)
            tex.append(f"{NAMES[m].replace('p', '$p$') if m == 'maintain' else NAMES[m]} & "
                       f"{r['width']:,} & {1e3 * r['pre']:.1f} & {r['iters']:.3f} & "
                       f"{r['total']:.3f} & {pm:.3f} \\\\")
        ag = d['agreement']
        print(f"   agreement: max rel RSS diff "
              f"{max(v['max_rel_rss_diff'] for v in ag.values()):.2g}, max |beta| diff "
              f"{max(v['max_abs_beta_diff'] for v in ag.values()):.2g}, |U| = "
              f"{d['info']['U_size']}, distinct candidate sets "
              f"{d['info']['distinct_candidate_sets']}, per-beta0 sets "
              f"{d['info']['distinct_sets_per_beta0']}, per-beta0 |U| {d['info']['U_size_per_beta0']}")
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with open(os.path.join(R, f'table_cmtp{sfx}.csv'), 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        with open(os.path.join(R, f'table_cmtp{sfx}.tex'), 'w') as fh:
            fh.write('\n'.join(tex) + '\n')
        print('wrote', os.path.join(R, f'table_cmtp{sfx}.csv'))


if __name__ == '__main__':
    main()
