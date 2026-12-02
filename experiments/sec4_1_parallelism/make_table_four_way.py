"""Print Table 2 (Section 4.1) and the objective comparison in its text from
results/four_way_<tag>.json and results/four_way_<tag>_objectives.csv.

    python experiments/sec4_1_parallelism/make_table_four_way.py            # tag 'zeros'
    python experiments/sec4_1_parallelism/make_table_four_way.py --tag zeros_quick

Prints the LaTeX rows in the layout of the paper, the time of every arm, and for every pair
of arms the number of configurations with the same support and the relative objective
difference. Writes results/four_way_<tag>_table.txt.
"""
import argparse
import csv
import itertools
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

LABEL = {"gpu_parallel": "GPU ParaDeAl", "gpu_iterative": "GPU iterative", "cpu_parallel": "CPU ParaDeAl",
         "cpu_iterative": "CPU iterative", "package_gpu": "package fit, GPU", "package_cpu": "package fit, CPU"}


def cell(a, C):
    if a is None:
        return "--"
    return f"{a['median_s']:.3f}s \\ ({a['median_s'] / C * 1e3:.3f}ms)"


def ratio(x, y):
    return f"${x / y:.1f}\\times$" if x / y >= 1 else f"${x / y:.2f}\\times$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="zeros")
    ap.add_argument("--resdir", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    d = json.load(open(os.path.join(a.resdir, f"four_way_{a.tag}.json")))
    info, arms = d["info"], d["arms"]
    C = info["n_configs"]
    L = []
    P = L.append
    P(f"Table 2: {C} configurations, n={info['n']}, p={info['p']}, {info['iters']} iterations, "
      f"median of {info['reps']} after one warm-up, grid={info['grid']}, gpu={info['gpu']}, "
      f"CPU threads={info['threads']}")
    gp, gi, cp, ci = (arms.get(k) for k in ("gpu_parallel", "gpu_iterative", "cpu_parallel", "cpu_iterative"))
    gname = (info["gpu"] or "GPU").replace("NVIDIA ", "")
    P("")
    P(r"\textbf{Hardware} & \textbf{ParaDeAl} & \textbf{Iterative} & \textbf{Speedup} \\")
    P(f"GPU ({gname}) & {cell(gp, C)} & {cell(gi, C)} & "
      f"{ratio(gi['median_s'], gp['median_s']) if gp and gi else '--'} \\\\")
    P(f"CPU ({info['threads']} threads) & {cell(cp, C)} & {cell(ci, C)} & "
      f"{ratio(ci['median_s'], cp['median_s']) if cp and ci else '--'} \\\\")
    P(r"\textbf{Speedup} (GPU / CPU) & "
      f"{ratio(cp['median_s'], gp['median_s']) if cp and gp else '--'} & "
      f"{ratio(ci['median_s'], gi['median_s']) if ci and gi else '--'} & "
      f"{ratio(ci['median_s'], gp['median_s']) if ci and gp else '--'} \\\\")
    P("")
    P(f"{'arm':<20}{'median (s)':>12}   timed reps")
    for k, v in arms.items():
        P(f"{LABEL.get(k, k):<20}{v['median_s']:>12.4f}   {[round(t, 4) for t in v['times_s']]}")

    # objective and support agreement between arms (text of Section 4.1)
    rows = list(csv.DictReader(open(os.path.join(a.resdir, f"four_way_{a.tag}_objectives.csv"))))
    names = [k for k in arms if f"F_{k}" in rows[0]]
    F = {k: np.array([float(r[f"F_{k}"]) for r in rows]) for k in names}
    S = {k: np.array([r[f"supp_{k}"] for r in rows]) for k in names}
    P("")
    P("Objective agreement, F = ||y - X b||^2 + l1 ||b||_1 + l2 ||b||^2 in float64:")
    P(f"{'pair':<36}{'same support':>14}{'max rel dF':>12}{'median rel dF':>15}{'# > 1e-3':>10}")
    for x, y in itertools.combinations(names, 2):
        rel = np.abs(F[x] - F[y]) / np.minimum(F[x], F[y])
        same = int((S[x] == S[y]).sum())
        P(f"{LABEL.get(x, x) + ' vs ' + LABEL.get(y, y):<36}{f'{same}/{C}':>14}{rel.max():>12.2e}"
          f"{np.median(rel):>15.2e}{int((rel > 1e-3).sum()):>10}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.resdir, f"four_way_{a.tag}_table.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
