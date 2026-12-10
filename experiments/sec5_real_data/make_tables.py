"""Table 9 (Section 5.4) and Table 15 (Appendix M) of the paper.

    python make_tables.py [--table hard|soft|all] [--datasets ...] [--grids 10 30 100]
    python make_tables.py --quick            # Air Quality, 10x10 only

Reads results/scores/*.csv (score.py), results/paradeal/*.json and results/competitors/*.json.
Panel (a): runtime per grid (median of the ParaDeAl trials; competitor runtime with its speedup
competitor / ParaDeAl in parentheses) and the mean over the pooled configurations of the three
grids of competitor / ParaDeAl for the optimization objective and the clipped test error. The
"ParaDeAl (no swaps)" row divides L0Learn's values by those of ParaDeAl without pair swaps.
Panel (b): the same ratios in the L0 modes by support size k (1-5, 6-20, 21-50, 51-100, >100).

In the L0 modes, the overall ratios (panel (a) and the "All" column of panel (b)) give the
configurations with k > 100 the combined weight of one average bin, where the average is taken
over the four bins with k <= 100. Supports larger than 100 make up a large share of the 100x100
grids and would otherwise dominate the average. The per-bin ratios and the configuration counts
are not reweighted. The L1+L2 mode has no k, so its ratios are plain means.

Prints the rows in the paper's layout and writes results/tables/res_<table>.{md,json}; the JSON
is what make_figure.py plots.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

BINS = [("1-5", 1, 5), ("6-20", 6, 20), ("21-50", 21, 50), ("51-100", 51, 100), (">100", 101, 10**9)]
MODE_NAME = {"L0L1": "L0+L1", "L0L2": "L0+L2", "L1L2": "L1+L2", "L0L1L2": "L0+L1+L2"}
METHOD_NAME = {"L0Learn": "L0Learn (CPU)", "glmnet": "glmnet (CPU)", "sklearn": "scikit-learn (CPU)",
               "skglm": "skglm (CPU)"}


def jload(p):
    p = Path(p)
    return json.load(open(p)) if p.exists() else None


def pd_runtime(ds, mode, G, v):
    j = jload(common.PDR / f"{common.tag(ds, mode, G)}_{v}.json")
    return None if j is None else j["runtime_s"]


def comp_runtime(ds, mode, G, method):
    suffix = "_R.json" if method in ("L0Learn", "glmnet") else f"_{method}.json"
    j = jload(common.comp_file(ds, mode, G, G, suffix))
    return None if j is None else j["runtime_s"]


def pooled(ds, mode, grids):
    import pandas as pd
    parts = [pd.read_csv(f) for G in grids if (f := common.SCORES / f"{common.tag(ds, mode, G)}.csv").exists()]
    return pd.concat(parts, ignore_index=True) if parts else None


def ratios(df, comp, ref, mask=None):
    """Mean over configurations of comp / ref for the objective and the clipped test error."""
    if df is None or f"{comp}_obj" not in df or f"{ref}_obj" not in df:
        return None
    o = df[f"{comp}_obj"] / df[f"{ref}_obj"]
    t = df[f"{comp}_testclip"] / df[f"{ref}_testclip"]
    m = o.notna() & t.notna()
    if mask is not None:
        m &= mask
    if not m.any():
        return None
    return {"obj": float(o[m].mean()), "test": float(t[m].mean()), "n": int(m.sum())}


def balanced_ratios(df, comp, ref):
    """Overall ratios with the k > 100 bin weighted as one average bin (see the module docstring).
    "n" is the actual number of configurations."""
    if df is None:
        return None
    parts = [ratios(df, comp, ref, (df["k"] >= lo) & (df["k"] <= hi)) for _, lo, hi in BINS]
    low, big = parts[:4], parts[4]
    n_low = [p["n"] if p else 0 for p in low]
    if sum(n_low) == 0 and big is None:
        return None
    weights = [n for n in n_low] + [sum(n_low) / 4 if big else 0.0]
    vals = [p for p in low] + [big]
    den = sum(w for w, v in zip(weights, vals) if v)
    out = {c: sum(w * v[c] for w, v in zip(weights, vals) if v) / den for c in ("obj", "test")}
    out["n"] = sum(n_low) + (big["n"] if big else 0)
    return out


def dataset_block(ds, grids):
    """Every number of one dataset's block of the table."""
    out = {"dataset": ds, "grids": list(grids), "rows": [], "by_k": {}}
    for mode in ("L0L1", "L0L2"):
        df = pooled(ds, mode, grids)
        sw = {G: pd_runtime(ds, mode, G, "swap") for G in grids}
        ns = {G: pd_runtime(ds, mode, G, "noswap") for G in grids}
        cr = {G: comp_runtime(ds, mode, G, "L0Learn") for G in grids}
        out["rows"] += [
            {"mode": mode, "method": "ParaDeAl (pair swaps)", "runtime": sw, "speedup": None,
             "ratios": {"obj": 1.0, "test": 1.0} if df is not None and "swap_obj" in df else None},
            {"mode": mode, "method": "ParaDeAl (no swaps)", "runtime": ns, "speedup": None,
             "ratios": balanced_ratios(df, "L0Learn", "noswap")},
            {"mode": mode, "method": "L0Learn (CPU)", "runtime": cr,
             "speedup": {G: (cr[G] / sw[G] if cr[G] and sw[G] else None) for G in grids},
             "ratios": balanced_ratios(df, "L0Learn", "swap")}]
        if df is not None:
            bk = {}
            for v, name in (("swap", "ParaDeAl"), ("noswap", "No pair swaps")):
                cells = {}
                for b, lo, hi in BINS:
                    cells[b] = ratios(df, "L0Learn", v, (df["k"] >= lo) & (df["k"] <= hi))
                cells["All"] = balanced_ratios(df, "L0Learn", v)
                bk[name] = cells
            bk["Configurations"] = {b: int(((df["k"] >= lo) & (df["k"] <= hi)).sum()) for b, lo, hi in BINS + [("All", 1, 10**9)]}
            out["by_k"][mode] = bk
    df = pooled(ds, "L1L2", grids)
    fi = {G: pd_runtime(ds, "L1L2", G, "fista") for G in grids}
    out["rows"].append({"mode": "L1L2", "method": "ParaDeAl", "runtime": fi, "speedup": None,
                        "ratios": {"obj": 1.0, "test": 1.0} if df is not None and "fista_obj" in df else None})
    for m in ("glmnet", "sklearn", "skglm"):
        cr = {G: comp_runtime(ds, "L1L2", G, m) for G in grids}
        out["rows"].append({"mode": "L1L2", "method": METHOD_NAME[m], "runtime": cr,
                            "speedup": {G: (cr[G] / fi[G] if cr[G] and fi[G] else None) for G in grids},
                            "ratios": ratios(df, m, "fista")})
    out["rows"].append({"mode": "L0L1L2", "method": "ParaDeAl", "speedup": None, "ratios": None,
                        "runtime": {G: pd_runtime(ds, "L0L1L2", G, "final") for G in grids}})
    return out


def fmt_ratio(x, nd):
    return "--" if x is None else f"{x:.{nd}f}"


def render(blocks, title):
    L = [f"## {title}", "", "(a) Runtime (s) (speedup), and competitor / ParaDeAl over all configurations", "",
         "| Dataset | Mode | Method | " + " | ".join(f"{G}x{G}" for G in blocks[0]["grids"]) + " | Objective | Test error |",
         "|---|---|---|" + "---|" * len(blocks[0]["grids"]) + "---|---|"]
    for b in blocks:
        last_mode = None
        for r in b["rows"]:
            cells = []
            for G in b["grids"]:
                t = r["runtime"].get(G)
                s = (r["speedup"] or {}).get(G)
                cells.append(common.fmt_num(t) + (f" ({common.fmt_num(s)}x)" if s else ""))
            rt = r["ratios"] or {}
            L.append(f"| {common.DISPLAY[b['dataset']] if last_mode is None else ''} | "
                     f"{MODE_NAME[r['mode']] if r['mode'] != last_mode else ''} | {r['method']} | " + " | ".join(cells)
                     + f" | {fmt_ratio(rt.get('obj'), 3)} | {fmt_ratio(rt.get('test'), 2)} |")
            last_mode = r["mode"]
    L += ["", "(b) L0Learn / ParaDeAl by support size k, pooled over the grids (objective | test error)", "",
          "| Dataset | Mode | Row | " + " | ".join(b for b, _, _ in BINS) + " | All | " + " | ".join(b for b, _, _ in BINS) + " | All |",
          "|---|---|---|" + "---|" * 12]
    for b in blocks:
        for mode, bk in b["by_k"].items():
            keys = [x for x, _, _ in BINS] + ["All"]
            for name in ("Configurations", "ParaDeAl", "No pair swaps"):
                if name == "Configurations":
                    cells = [str(bk[name][x]) for x in keys] + [""] * 6
                else:
                    cells = [fmt_ratio((bk[name][x] or {}).get("obj"), 3) for x in keys] + \
                            [fmt_ratio((bk[name][x] or {}).get("test"), 2) for x in keys]
                L.append(f"| {common.DISPLAY[b['dataset']]} | {MODE_NAME[mode]} | {name} | " + " | ".join(cells) + " |")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--table", choices=["hard", "soft", "all"], default="all")
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--grids", nargs="+", type=int, default=list(common.GRIDS))
    ap.add_argument("--quick", action="store_true", help="Air Quality, 10x10")
    ap.add_argument("--name", default=None, help="output name (default res_<table>)")
    a = ap.parse_args()
    if a.quick:
        a.datasets, a.grids, a.name = ["airquality"], [10], a.name or "res_quick"
    common.TABLES.mkdir(parents=True, exist_ok=True)
    tables = {"hard": common.HARD, "soft": common.SOFT}
    todo = {"custom": a.datasets} if a.datasets else ({a.table: tables[a.table]} if a.table != "all" else tables)
    for tname, dss in todo.items():
        blocks = [dataset_block(ds, a.grids) for ds in dss]
        name = a.name or f"res_{tname}"
        title = {"hard": "Table 9: datasets with strong correlations",
                 "soft": "Table 15: polynomial datasets"}.get(tname, "Table: " + ", ".join(dss))
        md = render(blocks, title)
        print(md)
        (common.TABLES / f"{name}.md").write_text(md)
        common.write_json(common.TABLES / f"{name}.json", blocks)


if __name__ == "__main__":
    main()
