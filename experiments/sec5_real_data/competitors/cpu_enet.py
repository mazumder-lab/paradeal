"""scikit-learn and skglm elastic net on glmnet's (l1, l2) configurations, one fit per
configuration from zero (no path, no warm start), on one CPU core.

    python cpu_enet.py {sklearn,skglm} <dataset> <G> [--G2 G2] [--subset 50] [--budget-h 4]

Fitting every configuration one by one is infeasible on the large grids (10,000 fits at
p = 283,128), so a fixed random subset of at most 50 configurations (seed 0, the same for both
libraries) is fitted, and the full-grid time is the per-configuration average times the grid
size. If fitting is slow it stops after --budget-h hours (but not before 10 fits).

Conversion from ||y - Xw||^2 + l1 ||w||_1 + l2 ||w||^2 to the scikit-learn / skglm form
(1/2n)||y - Xw||^2 + a r ||w||_1 + a (1 - r)/2 ||w||^2 (divide by 2n):  a r = l1 / 2n,  a (1 - r) = l2 / n.

Settings (Appendix J of the paper): scikit-learn 1.2.2 ElasticNet, fit_intercept=False,
precompute=False, selection="cyclic", tol=1e-4, max_iter=10000; skglm 0.3.1 ElasticNet,
fit_intercept=False, tol=1e-4, one untimed warm-up fit (Numba compilation). Set
OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=NUMBA_NUM_THREADS=1 (the Slurm scripts do).

Measured: runtime (perf_counter around each fit only; X is converted to Fortran float64 once,
beforehand) and storage (peak resident memory above the resident data; Linux only).
Outputs: results/competitors/<ds>_L1L2_<G>x<G>_<lib>.json and _<lib>_coef.npz (rows = idx).
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402


def rss_kb(field="VmRSS"):
    try:
        for line in open("/proc/self/status"):
            if line.startswith(field + ":"):
                return int(line.split()[1])
    except OSError:
        return 0


def reset_peak_rss():
    try:
        with open("/proc/self/clear_refs", "w") as fh:
            fh.write("5")
    except OSError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("lib", choices=["sklearn", "skglm"])
    ap.add_argument("dataset")
    ap.add_argument("G", type=int)
    ap.add_argument("--G2", type=int, default=None)
    ap.add_argument("--subset", type=int, default=50)
    ap.add_argument("--budget-h", type=float, default=4.0)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--comp-dir", default=None, help="where the glmnet outputs are (default results/competitors)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    G1, G2 = a.G, a.G2 or a.G
    out = Path(a.out_dir or common.COMP); out.mkdir(parents=True, exist_ok=True)
    t = common.tag(a.dataset, "L1L2", G1, G2)
    rows = common.tuples(a.dataset, "L1L2", G1, G2, a.comp_dir)
    idx = common.cpu_subset(len(rows), a.subset)

    d = common.load_dataset(a.dataset, a.data_dir)
    X = np.asfortranarray(d["X_train"].numpy().astype(np.float64))
    y = d["y_train"].numpy().astype(np.float64)
    del d
    n, p = X.shape
    if a.lib == "sklearn":
        import sklearn
        from sklearn.linear_model import ElasticNet
        version = sklearn.__version__
        make = lambda al, r: ElasticNet(alpha=al, l1_ratio=r, fit_intercept=False, max_iter=10000,
                                        tol=1e-4, precompute=False, selection="cyclic")
    else:
        import skglm
        from skglm import ElasticNet
        version = skglm.__version__
        make = lambda al, r: ElasticNet(alpha=al, l1_ratio=r, fit_intercept=False, tol=1e-4)
    make(1.0, 0.5).fit(X[:, :50], y)               # untimed warm-up (numba compilation, imports)

    resident = rss_kb()
    reset_peak_rss()
    B = np.zeros((len(idx), p), dtype=np.float32)
    times, n_warn = [], 0
    for j, i in enumerate(idx):
        if sum(times) > a.budget_h * 3600 and j >= 10:   # keep the job inside its time limit
            idx, B = idx[:j], B[:j]
            break
        l1, l2 = rows[i]["l1"], rows[i]["l2"]
        a1, a2 = l1 / (2 * n), l2 / n
        al = a1 + a2
        r = a1 / al
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            t0 = time.perf_counter()
            m = make(al, r).fit(X, y)
            times.append(time.perf_counter() - t0)
            n_warn += sum("converge" in str(x.message).lower() for x in w)
        B[j] = m.coef_
    peak = rss_kb("VmHWM")

    from paradeal import SparseCoef
    common.save_coef(out / f"{t}_{a.lib}_coef.npz", SparseCoef.from_dense(B))
    np.save(out / f"{t}_{a.lib}_idx.npy", idx)
    avg = float(np.mean(times))
    res = {"dataset": a.dataset, "mode": "L1L2", "G1": G1, "G2": G2, "method": a.lib, "version": version,
           "n": n, "p": p, "n_configs": len(rows), "configs_timed": len(idx), "idx": idx.tolist(),
           "avg_config_s": avg, "runtime_s": avg * len(rows), "runtime_estimated": len(idx) < len(rows),
           "timed_total_s": float(np.sum(times)), "convergence_warnings": n_warn,
           "peak_extra_mb": (peak - resident) / 1024, "peak_rss_mb": peak / 1024,
           "data_resident_mb": resident / 1024}
    common.write_json(out / f"{t}_{a.lib}.json", res)
    print(json.dumps({k: v for k, v in res.items() if k != "idx"}), flush=True)


if __name__ == "__main__":
    main()
