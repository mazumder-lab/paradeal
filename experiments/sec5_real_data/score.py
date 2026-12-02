"""Score every method of one run with the same code, per configuration.

    python score.py <dataset> <mode> <G> [--variants ...]
    python score.py --quick                   # Air Quality 10x10, every mode

For each configuration of ParaDeAl's run (the competitor's distinct tuples, see common.tuples):
    <m>_obj       optimization objective ||y - Xb||^2 + l1 ||b||_1 + l2 ||b||_2^2 on the training data
                  (no L0 term; l1 = 0 in L0L2, l2 = 0 in L0L1), float64
    <m>_test      test error ||y_test - X_test b||^2
    <m>_testclip  the same with every test feature clipped to its training range (the "Test
                  error" column of Tables 9 and 15; Appendix K of the paper)
    <m>_nnz       support size
for m in the ParaDeAl variants found in results/paradeal (swap, noswap, last, fista, ...) and the
competitors: L0Learn (L0 modes) or glmnet (L1L2) on the solution each tuple came from, and
scikit-learn / skglm on their subset of configurations (NaN elsewhere). In the L0 modes also
<v>_same_support and <v>_jaccard (|A & B| / |A | B|) of each ParaDeAl variant against L0Learn.
yy_train is ||y_train||^2 (objective / yy_train is the relative training error).

Output: results/scores/<ds>_<mode>_<G>x<G>.csv. Loads the data in float64 (GPU if available).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

PD_VARIANTS = ["swap", "noswap", "last", "fista", "pgd1k", "pgd5k", "pgd10k", "final"]


def load_cpu(ds, G, lib, comp_dir):
    """(idx, SparseCoef) of a scikit-learn / skglm run, or None if there is none."""
    f = common.comp_file(ds, "L1L2", G, G, f"_{lib}_coef.npz", comp_dir)
    if not f.exists():
        return None
    meta = json.load(open(common.comp_file(ds, "L1L2", G, G, f"_{lib}.json", comp_dir)))
    return np.array(meta["idx"]), common.load_coef(f)


def score(ds, mode, G, data=None, variants=None, data_dir=None, comp_dir=None, pd_dir=None, out_dir=None):
    import pandas as pd
    import torch
    import paradeal
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    pd_dir = Path(pd_dir or common.PDR)
    t = common.tag(ds, mode, G)
    found = [v for v in (variants or PD_VARIANTS) if (pd_dir / f"{t}_{v}_coef.npz").exists()]
    if not found:
        print("no ParaDeAl outputs for", t); return None
    d = data or common.load_dataset(ds, data_dir)
    Xtr, ytr = d["X_train"].to(dev, torch.float64), d["y_train"].to(dev, torch.float64)
    Xte, yte = d["X_test"].to(dev, torch.float64), d["y_test"].to(dev, torch.float64)
    Xtc = torch.minimum(torch.maximum(Xte, Xtr.amin(0)), Xtr.amax(0))
    p = Xtr.shape[1]
    rows = common.tuples(ds, mode, G, G, comp_dir)
    l1 = np.array([r["l1"] for r in rows]); l2 = np.array([r["l2"] for r in rows])
    df = pd.DataFrame({"config": np.arange(len(rows)), "r_id": [r["r_id"] for r in rows],
                       "k": [r["k"] for r in rows], "l1": l1, "l2": l2})
    df["yy_train"] = float((ytr * ytr).sum())

    def put(m, B, sel=None):
        sel = np.arange(len(rows)) if sel is None else sel
        cols = {f"{m}_obj": paradeal.objective(Xtr, ytr, B, l1[sel], l2[sel], device=dev),
                f"{m}_test": paradeal.objective(Xte, yte, B, 0.0, 0.0, device=dev),
                f"{m}_testclip": paradeal.objective(Xtc, yte, B, 0.0, 0.0, device=dev),
                f"{m}_nnz": B.nnz()}
        for c, v in cols.items():
            full = np.full(len(rows), np.nan)
            full[sel] = v
            df[c] = full

    pd_coef = {}
    for v in found:
        meta = json.load(open(pd_dir / f"{t}_{v}.json"))
        assert [r["r_id"] for r in meta["rows"]] == [r["r_id"] for r in rows], f"{t}_{v}: configurations differ"
        pd_coef[v] = common.load_coef(pd_dir / f"{t}_{v}_coef.npz")
        put(v, pd_coef[v])
    if mode != "L0L1L2":
        cfg, meta = common.load_r_configs(ds, mode, G, G, comp_dir)
        Br = common.load_r_coef(ds, mode, G, G, p, len(cfg), comp_dir)
        by_id = {c["id"]: i for i, c in enumerate(cfg)}
        Br = Br.select(np.array([by_id[r["r_id"]] for r in rows]))
        comp = meta["method"]
        put(comp, Br)
        if mode in common.L0_MODES:
            sr = common.supports(Br)
            for v, B in pd_coef.items():
                sp = common.supports(B)
                df[f"{v}_same_support"] = [float(a == b) for a, b in zip(sp, sr)]
                df[f"{v}_jaccard"] = [len(a & b) / max(1, len(a | b)) for a, b in zip(sp, sr)]
    if mode == "L1L2":
        for lib in ("sklearn", "skglm"):
            got = load_cpu(ds, G, lib, comp_dir)
            if got is not None:
                put(lib, got[1], got[0])
    out = Path(out_dir or common.SCORES); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{t}.csv", index=False)
    summ = {m: {"obj_ratio": float(np.nanmean(df[f"{m}_obj"] / df[f"{found[0]}_obj"])),
                "testclip_ratio": float(np.nanmean(df[f"{m}_testclip"] / df[f"{found[0]}_testclip"]))}
            for m in [c[:-4] for c in df.columns if c.endswith("_obj")]}
    print(t, f"(ratios to {found[0]})", json.dumps(summ), flush=True)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("mode", nargs="?", choices=common.MODES)
    ap.add_argument("G", nargs="*", type=int, help="one or more grid sizes (default 10 30 100)")
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--quick", action="store_true", help="Air Quality 10x10, every mode")
    ap.add_argument("--all-modes", action="store_true", help="score every mode of the dataset")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--comp-dir", default=None)
    ap.add_argument("--pd-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    if a.quick:
        a.dataset, a.G, a.all_modes = "airquality", [10], True
    if not a.dataset:
        ap.error("give a dataset (or --quick)")
    modes = common.MODES if (a.all_modes or not a.mode) else [a.mode]
    d = common.load_dataset(a.dataset, a.data_dir)
    for mode in modes:
        for G in (a.G or common.GRIDS):
            try:
                score(a.dataset, mode, G, d, a.variants, a.data_dir, a.comp_dir, a.pd_dir, a.out_dir)
            except FileNotFoundError as e:
                print("skip", common.tag(a.dataset, mode, G), "missing", e.filename, flush=True)


if __name__ == "__main__":
    main()
