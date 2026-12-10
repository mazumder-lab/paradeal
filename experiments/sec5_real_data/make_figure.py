"""Panel (b) of Table 9 of the paper as a figure (res_hard_by_k.png).

L0Learn's objective (top) and test error (bottom) divided by those of ParaDeAl with pair swaps
(blue) or without them (orange), by support size k (lines; solid L0+L1, dashed L0+L2), and over
all configurations (bars; the k > 100 bin weighted as one average bin, as in make_tables.py).
With --table soft, the same figure for Table 15.

    python make_figure.py [--table hard|soft] [--out results/tables/res_hard_by_k.png]

Reads results/tables/res_<table>.json written by make_tables.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

BINS = ["1-5", "6-20", "21-50", "51-100", ">100"]
LABELS = ["1–5", "6–20", "21–50", "51–100", ">100"]
COL = {"ParaDeAl": "#1f5fbf", "No pair swaps": "#d9730d"}
LAB = {"ParaDeAl": "L0Learn ÷ ParaDeAl (pair swaps)", "No pair swaps": "L0Learn ÷ ParaDeAl (no swaps)"}
STY = {"L0L1": dict(ls="-", marker="o"), "L0L2": dict(ls="--", marker="s")}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", default="hard", help="hard, soft, or the name given to make_tables.py --name")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    name = a.table if a.table.startswith("res_") else f"res_{a.table}"
    blocks = json.load(open(common.TABLES / f"{name}.json"))
    out = Path(a.out or common.TABLES / f"{name}_by_k.png")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    val = lambda cell, key: np.nan if not cell else cell[key]
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    blocks = [b for b in blocks if b["by_k"]]
    fig, axes = plt.subplots(2, len(blocks), figsize=(3.5 * len(blocks), 4.7), constrained_layout=True, squeeze=False)
    xl = np.arange(5)
    xb = {"L0L1": 5.9, "L0L2": 7.1}
    w = 0.36
    for c, b in enumerate(blocks):
        for r, key in enumerate(["obj", "test"]):
            ax = axes[r, c]
            ax.axhline(1, color="#9a9a9a", lw=0.8, zorder=0)
            ax.axvline(5.25, color="#d0d0d0", lw=0.8, zorder=0)
            for mode, bk in b["by_k"].items():
                for v in ("ParaDeAl", "No pair swaps"):
                    y = [val(bk[v][x], key) for x in BINS]
                    ax.plot(xl, y, color=COL[v], lw=1.6, ms=5, **STY[mode])
                    off = -w / 2 if v == "ParaDeAl" else w / 2
                    ax.bar(xb[mode] + off, val(bk[v]["All"], key), width=w * 0.92, color=COL[v],
                           hatch=None if mode == "L0L1" else "////", edgecolor="white", lw=0.5)
            ax.set_xticks(list(xl) + [xb["L0L1"], xb["L0L2"]])
            ax.set_xticklabels(LABELS + ["All\nL0+L1", "All\nL0+L2"], fontsize=7.5)
            for t in ax.get_xticklabels()[:5]:
                t.set_rotation(35); t.set_ha("right"); t.set_rotation_mode("anchor")
            if r == 0:
                ax.set_title(common.DISPLAY[b["dataset"]], fontsize=10)
            else:
                ax.set_xlabel("support size $k$", fontsize=8.5)
            if c == 0:
                ax.set_ylabel("Objective ratio" if key == "obj" else "Test error ratio")
            ax.grid(axis="y", color="#ececec", lw=0.6)
            ax.set_axisbelow(True)
    h = [Line2D([], [], color=COL["ParaDeAl"], lw=1.8, label=LAB["ParaDeAl"]),
         Line2D([], [], color=COL["No pair swaps"], lw=1.8, label=LAB["No pair swaps"]),
         Line2D([], [], color="#555", ls="-", marker="o", ms=5, label="L0+L1"),
         Line2D([], [], color="#555", ls="--", marker="s", ms=5, label="L0+L2")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=8.5)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=220, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
