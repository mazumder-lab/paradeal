"""Figure 4 of Section 4.4 (results/as_runtime_vs_objective.png), drawn from your results.

Same design as the paper's figure: one panel per p, x = total runtime (ms, log scale,
including learning rate selection), y = objective divided by the better of the two arms;
open circle = no active set, filled = active set, arrow from the first to the second,
color = k (Okabe-Ito). Rows are those of Table 6 (TABLE6_ROWS in make_table.py), or every
cell present with --quick / --all.

Usage: python experiments/sec4_4_active_set/make_figure.py [--quick] [--all]
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt          # noqa: E402
import matplotlib.ticker                 # noqa: E402
from matplotlib.lines import Line2D      # noqa: E402

from make_table import RESULTS, TABLE6_ROWS, aggregate, cells, load_records   # noqa: E402

COL = {10: '#0072B2', 50: '#E69F00', 100: '#009E73', 250: '#CC79A7', 500: '#D55E00'}
EXTRA = ['#56B4E9', '#F0E442', '#000000', '#999999']
TICKS = {100000: [20, 30, 40], 300000: [50, 75, 100, 150], 1000000: [200, 400, 700, 1000]}


def p_label(p):
    e = len(str(p)) - 1
    lead = p / 10 ** e
    return rf'$p = 10^{e}$' if lead == 1 else rf'$p = {lead:g}\times10^{e}$'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--all', action='store_true')
    args = ap.parse_args()
    recs = load_records(quick=args.quick)
    want = cells(recs) if (args.all or args.quick) else TABLE6_ROWS
    rows = [r for r in (aggregate(recs, *c) for c in want) if r is not None]
    if not rows:
        print('no rows to plot')
        return
    ks = sorted({r['k'] for r in rows})
    col = {k: COL.get(k, EXTRA[i % len(EXTRA)]) for i, k in enumerate(ks)}
    ps = sorted({r['p'] for r in rows})

    plt.rcParams.update({'font.size': 11, 'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, len(ps), figsize=(11 * len(ps) / 3 + 0.5, 3.6), sharey=True,
                             squeeze=False)
    for ax, p in zip(axes[0], ps):
        for r in rows:
            if r['p'] != p:
                continue
            tn, ta, d = r['noas_total'], r['as_total'], r['obj_diff_pct'] / 100
            fn, fa = 1.0, 1.0 + d
            best = min(fn, fa)
            yn, ya = fn / best, fa / best
            c = col[r['k']]
            ax.annotate('', xy=(ta, ya), xytext=(tn, yn),
                        arrowprops=dict(arrowstyle='->', color=c, lw=1.6, shrinkA=5, shrinkB=5))
            ax.plot(tn, yn, 'o', mfc='white', mec=c, mew=2, ms=8, zorder=3)
            ax.plot(ta, ya, 'o', color=c, ms=8, zorder=3)
        ax.set_xscale('log')
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        if p in TICKS and not args.quick:
            ax.set_xticks(TICKS[p])
        ax.set_title(p_label(p), fontsize=11)
        ax.set_xlabel('total runtime (ms)')
        ax.grid(True, which='major', color='#dddddd', lw=0.6)
    axes[0][0].set_ylabel('objective / better of the two')
    handles = [Line2D([], [], marker='o', ls='', mfc='white', mec='#444444', mew=2, ms=8,
                      label='no active set'),
               Line2D([], [], marker='o', ls='', color='#444444', ms=8, label='active set')]
    handles += [Line2D([], [], marker='s', ls='', color=col[k], ms=8, label=f'$k = {k}$')
                for k in ks]
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    name = 'as_runtime_vs_objective' + ('_quick' if args.quick else '')
    out = os.path.join(RESULTS, name)
    fig.savefig(out + '.png', dpi=200, bbox_inches='tight')
    fig.savefig(out + '.pdf', bbox_inches='tight')
    print('saved', out + '.png', 'and .pdf')


if __name__ == '__main__':
    main()
