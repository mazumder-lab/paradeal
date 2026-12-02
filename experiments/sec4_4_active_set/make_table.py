"""Print Table 6 (Section 4.4) from results/as_p*.json.

Rows are the (p, k, |A|) cells of Table 6 (TABLE6_ROWS). With --all, every (p, k, m) present
in the results is printed instead (as for --quick runs). Writes results/table_as_main[_quick].csv
and .tex. Also holds the result loader used by make_figure.py (no torch needed).

Usage: python experiments/sec4_4_active_set/make_table.py [--quick] [--all]
"""
import argparse
import csv
import glob
import json
import os
import statistics as st

# (p, k, m) of the rows of Table 6, with |A| = m k
TABLE6_ROWS = [(100000, 10, 4), (100000, 50, 5), (100000, 100, 2),
               (300000, 10, 4), (300000, 50, 5), (300000, 100, 2), (300000, 500, 5),
               (1000000, 10, 3), (1000000, 50, 5), (1000000, 100, 2), (1000000, 250, 4),
               (1000000, 500, 2)]

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')


def load_records(quick=False, l1_count=1, results_dir=RESULTS):
    """All per-seed records of as_benchmark.py runs with the given C_l1, de-duplicated by
    (p, seed, k, arm, a_mult, C_l1); files are read in name order and later files win."""
    recs = {}
    for f in sorted(glob.glob(os.path.join(results_dir, 'as_p[0-9]*.json'))):
        if f.endswith('_quick.json') != quick:
            continue
        with open(f) as fh:
            for r in json.load(fh):
                if r.get('C_l1', 1) != l1_count:
                    continue
                key = (r['p'], r['seed'], r['k'], r['arm'], r.get('a_mult'), r.get('C_l1', 1))
                recs[key] = r
    return list(recs.values())


def aggregate(recs, p, k, m):
    """One table row: medians over seeds (as in the paper). None if the cell is missing."""
    base = {r['seed']: r for r in recs if r['p'] == p and r['k'] == k and r['arm'] == 'baseline'}
    act = {r['seed']: r for r in recs if r['p'] == p and r['k'] == k and r['arm'] == 'active'
           and r['a_mult'] == m}
    seeds = sorted(set(base) & set(act))
    if not seeds:
        return None
    b = [base[s] for s in seeds]
    a = [act[s] for s in seeds]
    med = lambda rs, q: st.median(r[q] for r in rs)
    row = dict(p=p, k=k, a_mult=m, seeds=seeds,
               noas_total=1e3 * med(b, 'seconds'), noas_solve=1e3 * med(b, 'solve_seconds'),
               noas_upd=med(b, 'full_updates'),
               as_total=1e3 * med(a, 'seconds'), as_solve=1e3 * med(a, 'solve_seconds'),
               as_upd=med(a, 'full_updates'), as_rounds=med(a, 'rounds'),
               obj_diff_pct=100 * st.median(st.mean(r['obj_rel_diff']) for r in a),
               noas_peak_mib=1024 * med(b, 'peak_extra_gib') if 'peak_extra_gib' in b[0] else None,
               as_peak_mib=1024 * med(a, 'peak_extra_gib') if 'peak_extra_gib' in a[0] else None,
               overlap_median=st.median(x for r in a for x in r['support_overlap']))
    row['speedup_total'] = row['noas_total'] / row['as_total']
    row['speedup_solve'] = row['noas_solve'] / row['as_solve']
    return row


def cells(recs):
    """All (p, k, m) present."""
    return sorted({(r['p'], r['k'], r['a_mult']) for r in recs if r['arm'] == 'active'})


def fmt(row):
    return (f"{row['noas_total']:7.1f} {row['noas_solve']:7.1f} {row['noas_upd']:4g} | "
            f"{row['as_total']:7.1f} {row['as_solve']:7.1f} {row['as_upd']:4g} | "
            f"{row['speedup_total']:5.2f}x {row['speedup_solve']:6.2f}x | {row['obj_diff_pct']:+6.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--all', action='store_true', help='every (p, k, |A|) in the results')
    args = ap.parse_args()
    recs = load_records(quick=args.quick)
    if not recs:
        print('no results in', RESULTS)
        return
    want = cells(recs) if (args.all or args.quick) else TABLE6_ROWS
    print(f"{'p':>8} {'k':>4} {'|A|':>4} | {'no active set: total solve upd':^22} | "
          f"{'active set: total solve upd':^22} | {'speedup tot / solve':^16} | obj diff"
          f"   (times in ms)")
    out = []
    for p, k, m in want:
        row = aggregate(recs, p, k, m)
        if row is None:
            continue
        pk = (f"  peak MiB {row['noas_peak_mib']:.0f}/{row['as_peak_mib']:.0f}"
              if row['noas_peak_mib'] is not None else '')
        print(f"{p:>8} {k:>4} {str(m) + 'k':>4} | {fmt(row)}  seeds {row['seeds']}{pk}")
        out.append(row)
    sfx = '_quick' if args.quick else ''
    keys = list(dict.fromkeys(q for r in out for q in r))
    with open(os.path.join(RESULTS, f'table_as_main{sfx}.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(out)
    with open(os.path.join(RESULTS, f'table_as_main{sfx}.tex'), 'w') as fh:
        for r in out:
            fh.write(f"{r['p']:g} & {r['k']} & ${r['a_mult']}k$ & {r['noas_total']:.1f} & "
                     f"{r['noas_solve']:.1f} & {r['noas_upd']:g} & {r['as_total']:.1f} & "
                     f"{r['as_solve']:.1f} & {r['as_upd']:g} & {r['speedup_total']:.2f}$\\times$ & "
                     f"{r['speedup_solve']:.2f}$\\times$ & ${r['obj_diff_pct']:+.1f}\\%$ \\\\\n")
    print('wrote', os.path.join(RESULTS, f'table_as_main{sfx}.csv'))


if __name__ == '__main__':
    main()
