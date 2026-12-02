"""ParaDeAl on the configurations chosen by the competitors (Section 5).

    python run_paradeal.py <dataset> <mode> <G> [--variants v1 v2 ...] [--trials 3]
    python run_paradeal.py --quick            # Air Quality 10x10, every mode, default variants

The configurations are taken from the L0Learn (L0L1, L0L2) or glmnet (L1L2, L0L1L2 with k = 50)
outputs in results/competitors (see common.tuples), and solved with paradeal.fit and
ParaDeAlConfig.section5(mode) plus the changes of each variant:

    variant   modes        options on top of ParaDeAlConfig.section5(mode)        used in
    swap      L0L1, L0L2   (none): lowest-objective support, then pair swaps     Tables 9 and 15, "ParaDeAl (pair swaps)"
    noswap    L0L1, L0L2   pair_swaps=False                                       "ParaDeAl (no swaps)"; Appendix P ("Lowest")
    last      L0L1, L0L2   pair_swaps=False, return_iterate="last"                Appendices O and P ("Last")
    fista     L1L2         (none): FISTA, 5,000 iterations, tolerance 1e-3       Tables 9 and 15
    pgd1k     L1L2         elastic_net_solver="proximal_gradient", 1,000 iters    Appendix L ("Three solvers for L1+L2")
    pgd5k     L1L2         elastic_net_solver="proximal_gradient", 5,000 iters    Appendix L
    pgd10k    L1L2         elastic_net_solver="proximal_gradient", 10,000 iters   Appendix L (Air Quality, 10x10)
    final     L0L1L2       (none): section5("L0L1L2") = last iterate, no swaps    Tables 9 and 15, L0+L1+L2 row

Each variant is solved --trials times (the paper reports the median of 3 runtimes); the
coefficients of the first trial are saved. Outputs: results/paradeal/<ds>_<mode>_<G>x<G>_<variant>.json
(runtimes, timings, memory, configurations with the R solution id) and _coef.npz.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

VARIANTS = {
    "swap": {},
    "noswap": {"pair_swaps": False},
    "last": {"pair_swaps": False, "return_iterate": "last"},
    "fista": {},
    "pgd1k": {"elastic_net_solver": "proximal_gradient", "elastic_net_max_iterations": 1000},
    "pgd5k": {"elastic_net_solver": "proximal_gradient", "elastic_net_max_iterations": 5000},
    "pgd10k": {"elastic_net_solver": "proximal_gradient", "elastic_net_max_iterations": 10000},
    "final": {},
}
MODE_OF = {"swap": "L0", "noswap": "L0", "last": "L0", "fista": "L1L2", "pgd1k": "L1L2", "pgd5k": "L1L2", "pgd10k": "L1L2",
           "final": "L0L1L2"}
DEFAULT = {"L0L1": ["noswap", "swap"], "L0L2": ["noswap", "swap"], "L1L2": ["fista"], "L0L1L2": ["final"]}


def run(ds, mode, G, variants, trials, device, data_dir=None, comp_dir=None, out_dir=None, data=None):
    import torch
    import paradeal
    out = Path(out_dir or common.PDR); out.mkdir(parents=True, exist_ok=True)
    rows = common.tuples(ds, mode, G, G, comp_dir)
    k = [0 if mode == "L1L2" else r["k"] for r in rows]      # L1L2 has no cardinality constraint
    cs = paradeal.tuples(k=k, lambda1=[r["l1"] for r in rows], lambda2=[r["l2"] for r in rows])
    d = data or common.load_dataset(ds, data_dir)
    dev = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    X, y = d["X_train"].to(dev), d["y_train"].to(dev)
    gpu = torch.cuda.get_device_name() if dev.startswith("cuda") else None
    for v in variants:
        kind = MODE_OF[v]
        if not (kind == mode or (kind == "L0" and mode in common.L0_MODES)):
            raise SystemExit(f"variant {v} does not apply to mode {mode}")
        cfg = paradeal.ParaDeAlConfig.section5(mode, device=dev, **VARIANTS[v])
        res_list = []
        for t in range(trials):
            r = paradeal.fit(X, y, cs, mode=mode, config=cfg)
            res_list.append(r)
            if dev.startswith("cuda"):
                torch.cuda.empty_cache()
            print(f"{ds} {mode} {G}x{G} {v} trial {t + 1}: {r.runtime_s:.3f} s  {r.summary()}", flush=True)
        r0 = res_list[0]
        rts = [r.runtime_s for r in res_list]
        name = f"{common.tag(ds, mode, G)}_{v}"
        common.save_coef(out / f"{name}_coef.npz", r0.coef)
        common.write_json(out / f"{name}.json", {
            "dataset": ds, "mode": mode, "G": G, "variant": v, "options": VARIANTS[v],
            "config": cfg.as_dict(), "n_configs": len(rows),
            "runtime_s": float(np.median(rts)), "runtime_trials_s": rts,
            "pair_swaps_s": float(np.median([r.timings.get("pair_swaps_s", 0.0) for r in res_list])),
            "timings_trials": [r.timings for r in res_list],
            "peak_memory_mb": None if r0.peak_memory_bytes is None else r0.peak_memory_bytes / 2**20,
            "chunk_size": r0.chunk_size, "sigma_max_sq": r0.sigma_max_sq,
            "objective_trials_max_rel_diff": float(max(np.max(np.abs(r.objective - r0.objective) / np.abs(r0.objective))
                                                       for r in res_list)),
            "device": dev, "gpu": gpu, "torch": torch.__version__, "paradeal": getattr(paradeal, "__version__", None),
            "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "rows": rows})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("dataset", nargs="?")
    ap.add_argument("mode", nargs="?", choices=common.MODES)
    ap.add_argument("G", nargs="?", type=int)
    ap.add_argument("--variants", nargs="+", default=None, choices=list(VARIANTS))
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--quick", action="store_true", help="Air Quality 10x10, all four modes, 1 trial")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--comp-dir", default=None, help="competitor outputs (default results/competitors)")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    if a.quick:
        d = common.load_dataset("airquality", a.data_dir)
        for mode in common.MODES:
            run("airquality", mode, 10, DEFAULT[mode], 1, a.device, a.data_dir, a.comp_dir, a.out_dir, d)
        return
    if not (a.dataset and a.mode and a.G):
        ap.error("give dataset, mode and G (or --quick)")
    run(a.dataset, a.mode, a.G, a.variants or DEFAULT[a.mode], a.trials, a.device, a.data_dir, a.comp_dir, a.out_dir)


if __name__ == "__main__":
    main()
