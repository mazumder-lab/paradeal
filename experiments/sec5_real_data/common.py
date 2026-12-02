"""Shared pieces of the Section 5 experiments: paths, datasets, competitor outputs, the
configuration tuples, and scoring.

Paths (all can be overridden by environment variables):
    PARADEAL_DATA      built datasets (<name>.pt, R binaries)    default <repo>/data
    PARADEAL_RAW       downloaded raw files                     default <repo>/data/raw
    PARADEAL_RESULTS   all outputs of these experiments         default experiments/sec5_real_data/results
Results layout:
    results/competitors/<ds>_<mode>_<G1>x<G2>_{configs.csv,coef_*.i32/f64,R.json}   (L0Learn, glmnet)
    results/competitors/<ds>_L1L2_<G1>x<G2>_{sklearn,skglm}{.json,_coef.npz}
    results/paradeal/<ds>_<mode>_<G>x<G>_<variant>{.json,_coef.npz}
    results/scores/<ds>_<mode>_<G>x<G>.csv                                         (one row per configuration)
    results/tables/                                                                 (tables, figure)
"""
import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:                      # use the repository's paradeal without installing
    sys.path.insert(0, str(REPO))

DATA = Path(os.environ.get("PARADEAL_DATA", REPO / "data"))
RAW = Path(os.environ.get("PARADEAL_RAW", DATA / "raw"))
RESULTS = Path(os.environ.get("PARADEAL_RESULTS", HERE / "results"))
COMP = RESULTS / "competitors"
PDR = RESULTS / "paradeal"
SCORES = RESULTS / "scores"
TABLES = RESULTS / "tables"

GRIDS = (10, 30, 100)
L0_MODES = ("L0L1", "L0L2")
MODES = ("L0L1", "L0L2", "L1L2", "L0L1L2")
K_L0L1L2 = 50                                      # L0+L1+L2 uses glmnet's (l1, l2) pairs with k = 50

# Datasets of Section 5. Strong correlations (Table 9) and polynomial features only
# (Table 15, Appendix M).
HARD = ["diabetes", "crime", "airquality"]
SOFT = ["crime_poly", "nhanes", "weather"]
DISPLAY = {"diabetes": "Diabetes", "crime": "Communities and Crime", "airquality": "Air Quality",
           "crime_poly": "Communities and Crime", "nhanes": "NHANES", "weather": "Weather"}


def tag(ds, mode, G1, G2=None):
    return f"{ds}_{mode}_{G1}x{G1 if G2 is None else G2}"


def load_dataset(ds, data_dir=None):
    """dict with X_train, y_train, X_test, y_test (float32 torch tensors), y_mean."""
    import torch
    return torch.load(Path(data_dir or DATA) / f"{ds}.pt", weights_only=False)


# ------------------------------------------------------------------ competitor outputs

def comp_file(ds, mode, G1, G2, suffix, comp_dir=None):
    """Path of a competitor output."""
    return Path(comp_dir or COMP) / f"{tag(ds, mode, G1, G2)}{suffix}"


def load_r_configs(ds, mode, G1, G2, comp_dir=None):
    """The solutions returned by L0Learn (L0 modes) or glmnet (L1L2): list of dicts with id, k,
    l1, l2 (already converted to ParaDeAl's objective, see competitors/baselines.R) and the run's
    metadata (runtime_s, ...)."""
    rows = list(csv.DictReader(open(comp_file(ds, mode, G1, G2, "_configs.csv", comp_dir))))
    for c in rows:
        for key in c:
            c[key] = float(c[key])
        c["id"] = int(c["id"]); c["k"] = int(c["k"])
    meta = json.load(open(comp_file(ds, mode, G1, G2, "_R.json", comp_dir)))
    return rows, meta


def load_r_coef(ds, mode, G1, G2, p, n_configs, comp_dir=None):
    """Coefficients of every R solution (row id - 1) as a paradeal.SparseCoef."""
    from paradeal import SparseCoef
    f = lambda s: comp_file(ds, mode, G1, G2, s, comp_dir)
    ids = np.fromfile(f("_coef_ids.i32"), dtype=np.int32).astype(np.int64)
    idx = np.fromfile(f("_coef_idx.i32"), dtype=np.int32).astype(np.int64)
    val = np.fromfile(f("_coef_val.f64"), dtype=np.float64)
    return SparseCoef(n_configs, p, ids - 1, idx, val)


def tuples(ds, mode, G1, G2=None, comp_dir=None):
    """ParaDeAl's configurations for one run, taken from the competitor's solutions as
    described in Appendix L of the paper: one configuration per distinct (k, l1, l2) in the order R returned them, with
    support size 0 dropped in the L0 modes. L0L1 / L0L2 come from L0Learn's path (k = its
    support size); L1L2 and L0L1L2 from glmnet's (l1, l2) pairs (L0L1L2 with k = 50).
    Each row keeps r_id, the R solution it came from."""
    G2 = G1 if G2 is None else G2
    src = "L1L2" if mode in ("L1L2", "L0L1L2") else mode
    cfg, _ = load_r_configs(ds, src, G1, G2, comp_dir)
    rows, seen = [], set()
    for c in cfg:
        k = K_L0L1L2 if mode == "L0L1L2" else c["k"]
        key = (k, round(c["l1"], 12), round(c["l2"], 12))
        if mode in L0_MODES and k == 0:
            continue
        if key in seen:
            continue
        seen.add(key)
        rows.append({"r_id": c["id"], "k": k, "l1": c["l1"], "l2": c["l2"]})
    return rows


def cpu_subset(n_rows, size=50, seed=0):
    """The fixed random subset of configurations fitted by scikit-learn and skglm."""
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=min(size, n_rows), replace=False))


# ------------------------------------------------------------------ ParaDeAl outputs

def save_coef(path, coef):
    np.savez(path, C=coef.C, p=coef.p, rows=coef.rows.astype(np.int32), cols=coef.cols.astype(np.int32),
             vals=coef.vals)


def load_coef(path):
    from paradeal import SparseCoef
    z = np.load(path)
    return SparseCoef(int(z["C"]), int(z["p"]), z["rows"].astype(np.int64), z["cols"].astype(np.int64), z["vals"])


def write_json(path, obj):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=float)


def supports(coef):
    return [frozenset(coef.cols[coef.start[i]:coef.start[i + 1]][coef.vals[coef.start[i]:coef.start[i + 1]] != 0].tolist())
            for i in range(coef.C)]


# ------------------------------------------------------------------ formatting

def fmt_num(x):
    """Runtimes as in the paper's tables: 3 significant digits, thousands separators."""
    if x is None or not np.isfinite(x):
        return "--"
    if abs(x) >= 1000:
        return f"{x:,.0f}"
    s = f"{x:#.3g}"
    return s[:-1] if s.endswith(".") else s
