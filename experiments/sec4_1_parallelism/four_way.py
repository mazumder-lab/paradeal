"""Section 4.1, Table 2: GPU / CPU x parallel (ParaDeAl) / iterative, 3,125 configurations.

    python experiments/sec4_1_parallelism/four_way.py                 # all four arms, grid of Table 2
    python experiments/sec4_1_parallelism/four_way.py --quick         # small smoke version
    python experiments/sec4_1_parallelism/four_way.py --arms gpu_parallel --reps 3

Every arm runs support selection for exactly --iters iterations with no early termination,
one untimed warm-up and --reps timed repetitions (median reported), with a device
synchronization before every clock reading. The warm-up of each arm also returns its
coefficients, which are scored in float64 for the objective comparison in the text of
Section 4.1. Writes results/four_way_<tag>.json and results/four_way_<tag>_objectives.csv;
make_table_four_way.py prints the table.

Arms:
  gpu_parallel, gpu_iterative, cpu_parallel, cpu_iterative   the arms of Table 2 (kernels.py)
  package_gpu, package_cpu   paradeal.fit with the same support selection update (value_modification=False,
                             support_selection_ridge_step="proximal")
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))   # repo root, for `import paradeal`
import kernels as K  # noqa: E402

ALL_ARMS = ["gpu_parallel", "gpu_iterative", "cpu_parallel", "cpu_iterative"]


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default=",".join(ALL_ARMS),
                    help="comma list of " + ", ".join(ALL_ARMS + ["package_gpu", "package_cpu"]))
    ap.add_argument("--grid", choices=list(K.GRIDS), default="zeros",
                    help="lambda grid: 'zeros' = run behind the published timings (default); "
                         "'positive' = grid stated in the text")
    ap.add_argument("--inits", choices=["published", "stated"], default="published",
                    help="'published' = 5 Gaussian starts x 0.1 of the published run; "
                         "'stated' = zeros/ones/-ones/Gaussian/uniform, as listed in Section 4.1")
    ap.add_argument("--data", choices=["published", "make_synthetic"], default="published",
                    help="'published' = the published instance; 'make_synthetic' = paradeal.make_synthetic "
                         "(Algorithm 8, a different draw)")
    ap.add_argument("--iters", type=int, default=None, help="fixed iteration budget (default 1000; quick 50)")
    ap.add_argument("--reps", type=int, default=None, help="timed repetitions after one warm-up (default 3; quick 1)")
    ap.add_argument("--threads", type=int, default=16, help="CPU threads for the CPU arms (paper: 16)")
    ap.add_argument("--product", choices=["Xbeta", "XTX"], default="Xbeta",
                    help="X^T(X beta) (as in the published run) or (X^T X) beta")
    ap.add_argument("--quick", action="store_true", help="tiny problem, 32 configurations, 50 iterations, 1 rep")
    ap.add_argument("--tag", default=None, help="output tag (default: <grid>[_quick])")
    ap.add_argument("--outdir", default=os.path.join(HERE, "results"))
    return ap.parse_args()


def setup(args):
    P = dict(K.PAPER)
    lam = K.GRIDS[args.grid]
    if args.quick:
        P = dict(K.QUICK)
        lam = P["lambdas"]
    iters = args.iters or P["iters"]
    reps = args.reps if args.reps is not None else (1 if args.quick else 3)
    if args.data == "published":
        X, Y, bstar, _ = K.make_data_published(P["n"], P["p"], P["m"], P["k_true"], P["snr_std_ratio"], P["seed"])
    else:
        X, Y, bstar, _ = K.make_data_package(P["n"], P["p"], P["k_true"], P["snr_std_ratio"] ** 2, P["seed"])
    mu = X @ bstar
    P["snr_realized"] = float((mu ** 2).sum() / ((Y - mu) ** 2).sum())
    assert K.check_standardized(X), "X must be standardized before solving"
    inits = (K.make_inits_published(P["c_beta"], P["p"], P["m"], P["init_scale"])
             if args.inits == "published" else K.make_inits_stated(P["p"], P["m"]))
    if args.inits == "stated":
        P["c_beta"] = inits.shape[0]
    return P, lam, iters, reps, X, Y, inits


def run_published_arm(arm, P, lam, iters, reps, X, Y, inits, product):
    dev = "cuda" if arm.startswith("gpu") else "cpu"
    Xd, Yd = X.to(dev), Y.to(dev)
    XTXd, XTYd = Xd.T @ Xd, Xd.T @ Yd             # formed once, outside every timer, shared
    ks, etas = P["ks"], P["etas"]
    ksd = torch.tensor(ks, dtype=torch.float32, device=dev)
    l1d = torch.tensor(lam, dtype=torch.float32, device=dev)
    l2d = torch.tensor(lam, dtype=torch.float32, device=dev)
    etad = torch.tensor(etas, device=dev)
    Ksd = K.ks_to_Ks(ksd, len(lam) * len(lam) * len(etas) * P["c_beta"], dev)
    b7 = K.full_betas(inits, len(ks), len(lam), len(lam), len(etas), dev)
    initd = inits.to(dev)
    tol = 1e-10                                       # unused: early_stop=False
    holder = {}

    if arm.endswith("parallel"):
        def run(collect=False):
            out, _ = K.IHT_7d(Yd, Xd, XTXd, XTYd, b7, l1d, l2d, etad, Ksd, tol, iters, False, product)
            if collect:
                holder["B"] = out.reshape(-1, P["p"] * P["m"])
            return out
    else:
        def run(collect=False):
            out, _ = K.solve_all_iterative(Yd, Xd, XTXd, XTYd, initd, ks, lam, lam, etas, tol, iters,
                                           early_stop=False, collect=collect, product=product)
            if collect:
                holder["B"] = out.reshape(-1, P["p"] * P["m"])
            return out

    # warm-up = the scored run (deterministic: same arithmetic as each timed repetition)
    t0 = time.perf_counter()
    run(collect=True)
    K.sync(dev)
    warm = time.perf_counter() - t0
    peaks = []
    times = []
    for _ in range(reps):
        if dev == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        run()
        K.sync(dev)
        times.append(time.perf_counter() - t0)
        if dev == "cuda":
            peaks.append(torch.cuda.max_memory_allocated())
    return dict(times_s=times, warmup_s=warm, peak_memory_bytes=max(peaks) if peaks else None), holder["B"].cpu()


def run_package_arm(arm, P, lam, iters, reps, X, Y, inits):
    """paradeal.fit on the same 3,125-configuration grid under a fixed iteration budget.

    With value_modification=False and support_selection_ridge_step="proximal" the package runs
    the support selection update of the published arms (l2 taken proximally, no value
    modification), so its supports and objectives match theirs; timings include the package's
    own overheads."""
    import paradeal
    dev = "cuda" if arm == "package_gpu" else "cpu"
    cs = paradeal.grid(k=P["ks"], lambda1=lam, lambda2=lam, eta=P["etas"], init=list(range(P["c_beta"])))
    cfg = paradeal.ParaDeAlConfig(
        device=dev, precision="float32", compute_allow_tf32=False,
        gradient="two_products",                      # X^T(X beta), as the published arm
        shrinking="max_iterations",                   # every loop runs to its cap (no early stop)
        support_selection_max_iterations=iters,       # the fixed 1,000-iteration budget
        memory_strategy="maintain_length_p",          # Maintaining Length p, as the published arm
        return_iterate="last",
        value_modification=False,                     # support selection only, as timed in the paper
        support_selection_ridge_step="proximal",      # soft(b - eta grad_LS, eta l1) / (1 + 2 eta l2)
        active_set=False, pair_swaps=False, divergence_guard=False, kkt_refinement=False,
        standardization="unit_std")                   # Section 4 data: std 1 columns
    Xn, yn = X.numpy(), Y.numpy().reshape(-1)
    res = None
    times = []
    for r in range(reps + 1):                         # first call = warm-up, untimed
        res = paradeal.fit(Xn, yn, cs, mode="L0L1L2", config=cfg, inits=inits.reshape(inits.shape[0], -1).numpy())
        if r:
            times.append(res.runtime_s)
    return dict(times_s=times, peak_memory_bytes=res.peak_memory_bytes, timings=res.timings), \
        torch.from_numpy(res.dense())


def main():
    args = parse()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(args.threads)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    has_cuda = torch.cuda.is_available()
    P, lam, iters, reps, X, Y, inits = setup(args)
    tag = args.tag or (args.grid + ("_quick" if args.quick else ""))
    os.makedirs(args.outdir, exist_ok=True)
    rows = K.config_table(P["ks"], lam, lam, P["etas"], P["c_beta"])
    C = len(rows)
    info = dict(n=P["n"], p=P["p"], m=P["m"], n_configs=C, iters=iters, reps=reps, grid=args.grid,
                lambdas=lam, ks=P["ks"], etas=P["etas"], c_beta=P["c_beta"], inits=args.inits, data=args.data,
                product=args.product, assembly="overarching", threads=torch.get_num_threads(),
                torch=torch.__version__, cuda_available=has_cuda,
                gpu=torch.cuda.get_device_name(0) if has_cuda else None,
                host=os.uname().nodename, job=os.environ.get("SLURM_JOB_ID"),
                y_sq_norm=float((Y ** 2).sum()), snr_realized=P["snr_realized"])
    print(json.dumps(info), flush=True)

    out_json = os.path.join(args.outdir, f"four_way_{tag}.json")
    prev = json.load(open(out_json)) if os.path.exists(out_json) else {}
    same_setup = all(prev.get("info", {}).get(key) == info.get(key) for key in ("n_configs", "inits", "data"))
    results = prev.get("arms", {}) if same_setup else {}
    obj_path = os.path.join(args.outdir, f"four_way_{tag}_objectives.csv")
    cols = {}
    if results and os.path.exists(obj_path):
        with open(obj_path) as f:
            for r in csv.DictReader(f):
                for kk, v in r.items():
                    cols.setdefault(kk, []).append(v)

    l1 = np.array([r[1] for r in rows]); l2 = np.array([r[2] for r in rows])
    for arm in arms:
        if arm.startswith(("gpu", "package_gpu")) and not has_cuda:
            print(f"[{arm}] skipped: no CUDA device", flush=True)
            continue
        print(f"[{arm}] running ...", flush=True)
        if arm in ALL_ARMS:
            rec, B = run_published_arm(arm, P, lam, iters, reps, X, Y, inits, args.product)
        elif arm in ("package_gpu", "package_cpu"):
            rec, B = run_package_arm(arm, P, lam, iters, reps, X, Y, inits)
        else:
            raise SystemExit(f"unknown arm {arm}")
        rec["median_s"] = statistics.median(rec["times_s"])
        rec["per_config_ms"] = rec["median_s"] / C * 1e3
        F = K.objectives64(X, Y, B, l1, l2)
        rec["F_sum"] = float(F.sum())
        results[arm] = rec
        cols[f"F_{arm}"] = [repr(float(v)) for v in F]
        cols[f"supp_{arm}"] = K.support_hashes(B)
        print(f"[{arm}] median {rec['median_s']:.4f}s  ({rec['per_config_ms']:.3f} ms/config)  "
              f"times {[round(t, 4) for t in rec['times_s']]}", flush=True)
        json.dump(dict(info=info, arms=results), open(out_json, "w"), indent=1)
        base = dict(k=[r[0] for r in rows], lambda1=[r[1] for r in rows], lambda2=[r[2] for r in rows],
                    eta=[r[3] for r in rows], init=[r[4] for r in rows])
        allc = {**base, **{kk: v for kk, v in cols.items() if kk not in base}}
        with open(obj_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(list(allc))
            w.writerows(zip(*allc.values()))
    print(f"wrote {out_json} and {obj_path}")
    print("DONE")


if __name__ == "__main__":
    main()
