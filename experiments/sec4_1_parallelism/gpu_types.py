"""Section 4.1, Table 3 ("Does a faster GPU help?"): the same workloads on one GPU.

Run once per GPU type (one job each), then make_table_gpu_types.py collects the files:

    python experiments/sec4_1_parallelism/gpu_types.py --crime-data /path/to/crime.pt
    python experiments/sec4_1_parallelism/gpu_types.py --quick          # smoke version

Workloads (median of --reps trials after an untimed warm-up, fp32, TF32 off):
  four_way    the GPU ParaDeAl cell of Table 2 (kernels.py)
  crime_l0l2  Crime, 30x30 grid, L0+L2 exactly as in Section 5: paradeal.fit with the Section 5
              configuration (lowest-objective support rule, then pair swaps)
  crime_l1l2  Crime, 30x30 grid, L1+L2 exactly as in Section 5: paradeal.fit with FISTA

The Crime grids are the configuration tuples in configs/crime_{L0L2,L1L2}_30x30.csv (the
30 x 30 configurations of Section 5 on Crime, with duplicates removed as in Section 5). The Crime training
data (X_train standardized to mean 0 / L2 norm 1, y_train centered) is built by the Section 5
data scripts; pass it with --crime-data (a torch .pt dict or .npz with X_train, y_train).

Writes results/gpu_types_<gpu tag>.json and results/gpu_types_<gpu tag>_objectives.csv.
"""
import argparse
import csv
import hashlib
import json
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
import kernels as K  # noqa: E402
import paradeal  # noqa: E402

DEFAULT_DATA = os.path.join(os.environ.get("PARADEAL_DATA", os.path.join(REPO, "data")), "crime.pt")


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workloads", default="four_way,crime_l0l2,crime_l1l2")
    ap.add_argument("--crime-data", default=DEFAULT_DATA,
                    help="Crime training data (.pt or .npz with X_train, y_train); default $PARADEAL_DATA/crime.pt")
    ap.add_argument("--reps", type=int, default=None, help="timed trials (default 3; quick 1)")
    ap.add_argument("--gpu-tag", default=None, help="name used in the output file (default: from the device name)")
    ap.add_argument("--quick", action="store_true",
                    help="small four_way problem and 20 Crime configurations per grid (a synthetic stand-in "
                         "if the Crime file is missing)")
    ap.add_argument("--outdir", default=os.path.join(HERE, "results"))
    return ap.parse_args()


def gpu_tag(name):
    for t in ("L40S", "H100", "H200", "B200", "A100", "V100"):
        if t in name:
            return t.lower()
    return name.replace("NVIDIA ", "").replace(" ", "_").lower()


def w_four_way(quick, reps):
    """GPU ParaDeAl arm of Table 2."""
    P = dict(K.QUICK if quick else K.PAPER)
    lam = P["lambdas"] if quick else K.GRIDS["zeros"]
    X, Y, _, _ = K.make_data_published(P["n"], P["p"], P["m"], P["k_true"], P["snr_std_ratio"], P["seed"])
    inits = K.make_inits_published(P["c_beta"], P["p"], P["m"], P["init_scale"])
    dev = "cuda"
    Xd, Yd = X.to(dev), Y.to(dev)
    XTX, XTY = Xd.T @ Xd, Xd.T @ Yd
    ks = torch.tensor(P["ks"], dtype=torch.float32, device=dev)
    l1 = torch.tensor(lam, dtype=torch.float32, device=dev)
    l2 = torch.tensor(lam, dtype=torch.float32, device=dev)
    eta = torch.tensor(P["etas"], device=dev)
    Ks = K.ks_to_Ks(ks, len(lam) ** 2 * len(P["etas"]) * P["c_beta"], dev)

    def run():
        b7 = K.full_betas(inits, len(P["ks"]), len(lam), len(lam), len(P["etas"]), dev)
        out, _ = K.IHT_7d(Yd, Xd, XTX, XTY, b7, l1, l2, eta, Ks, 1e-10, P["iters"])
        torch.cuda.synchronize()
        return out
    run()                                          # untimed warm-up
    times, peaks = [], []
    for _ in range(reps):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        out = run()                                # run() ends with a device synchronization
        times.append(time.perf_counter() - t0)
        peaks.append(torch.cuda.max_memory_allocated())
    rows = K.config_table(P["ks"], lam, lam, P["etas"], P["c_beta"])
    B = out.reshape(len(rows), -1)
    F = K.objectives64(X, Y, B, [r[1] for r in rows], [r[2] for r in rows])
    rec = dict(n_configs=len(rows), times_s=times, median_s=statistics.median(times),
               peak_memory_bytes=max(peaks), peak_memory_note="max_memory_allocated (absolute)")
    return rec, F, K.support_hashes(B)


def load_crime(path, quick):
    if not os.path.exists(path):
        if not quick:
            raise SystemExit(f"Crime data not found at {path}; build it with the Section 5 data scripts "
                             f"and pass --crime-data (or set PARADEAL_DATA)")
        print(f"[crime] {path} not found; quick mode uses a synthetic stand-in (n=300, p=2000)", flush=True)
        d = paradeal.make_synthetic(n=300, p=2000, k_star=10, snr=5.0, rho=0.5, seed=0)
        return d["X"].astype(np.float32), d["y"].astype(np.float32), "synthetic stand-in"
    if path.endswith(".npz"):
        z = np.load(path)
        return z["X_train"], z["y_train"], path
    d = torch.load(path)
    return d["X_train"], d["y_train"], path


def read_configs(mode, quick, p):
    rows = list(csv.DictReader(open(os.path.join(HERE, "configs", f"crime_{mode}_30x30.csv"))))
    if quick:
        rows = rows[:20]
    # The elastic net (L1L2) has no limit on k; the k column there is glmnet's support size.
    k = np.array([0 if mode == "L1L2" else min(int(r["k"]), p) for r in rows])
    l1 = np.array([float(r["lambda1"]) for r in rows])
    l2 = np.array([float(r["lambda2"]) for r in rows])
    return paradeal.tuples(k=k, lambda1=l1, lambda2=l2), l1, l2


def w_crime(mode, X, y, quick, reps):
    Xd = torch.as_tensor(X, dtype=torch.float32).cuda()
    yd = torch.as_tensor(y, dtype=torch.float32).reshape(-1).cuda()
    cs, l1, l2 = read_configs(mode, quick, Xd.shape[1])
    # Section 5 configuration, explicit: fp32, TF32 off, two-product gradient, Dynamic Shrinking,
    # ladder step search, active set (L0 modes), lowest-objective rule + pair swaps (L0L2),
    # FISTA 5k iterations at tolerance 1e-3 (L1L2). See docs/API.md.
    cfg = paradeal.ParaDeAlConfig.section5(mode).replace(
        device="cuda", precision="float32", compute_allow_tf32=False, gradient="two_products")
    times, peaks, res = [], [], None
    for _ in range(reps):                          # fit() runs its own untimed warm-up on CUDA
        res = paradeal.fit(Xd, yd, cs, mode=mode, config=cfg)
        times.append(res.runtime_s)
        peaks.append(res.peak_memory_bytes + res.resident_memory_bytes)
        torch.cuda.empty_cache()
    rec = dict(n_configs=len(cs), times_s=times, median_s=statistics.median(times),
               peak_memory_bytes=max(peaks), peak_memory_note="peak above resident + resident (absolute)",
               timings_last=res.timings, chunk_size=res.chunk_size)
    sup = [paradeal_hash(s) for s in res.supports()]
    del Xd
    torch.cuda.empty_cache()
    return rec, res.objective, sup


def paradeal_hash(s):
    return hashlib.sha1(np.asarray(s, dtype=np.int32).tobytes()).hexdigest()[:16]


def main():
    a = parse()
    if not torch.cuda.is_available():
        raise SystemExit("gpu_types.py needs a CUDA GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    reps = a.reps if a.reps is not None else (1 if a.quick else 3)
    name = torch.cuda.get_device_name(0)
    tag = (a.gpu_tag or gpu_tag(name)) + ("_quick" if a.quick else "")
    os.makedirs(a.outdir, exist_ok=True)
    info = dict(gpu=name, gpu_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
                torch=torch.__version__, cuda=torch.version.cuda, host=os.uname().nodename,
                job=os.environ.get("SLURM_JOB_ID"), reps=reps, quick=a.quick)
    print(json.dumps(info), flush=True)
    out, objs = {}, {}
    wl = [w.strip() for w in a.workloads.split(",") if w.strip()]
    crime = None
    for w in wl:
        print(f"[{w}] running ...", flush=True)
        if w == "four_way":
            rec, F, S = w_four_way(a.quick, reps)
        elif w in ("crime_l0l2", "crime_l1l2"):
            if crime is None:
                crime = load_crime(a.crime_data, a.quick)
                info["crime_data"] = crime[2]
            rec, F, S = w_crime("L0L2" if w == "crime_l0l2" else "L1L2", crime[0], crime[1], a.quick, reps)
        else:
            raise SystemExit(f"unknown workload {w}")
        out[w] = rec
        objs[w] = (F, S)
        print(f"[{w}] median {rec['median_s']:.3f}s  trials {[round(t, 3) for t in rec['times_s']]}  "
              f"peak {rec['peak_memory_bytes'] / 1e9:.2f} GB", flush=True)
    json.dump(dict(info=info, workloads=out), open(os.path.join(a.outdir, f"gpu_types_{tag}.json"), "w"), indent=1)
    with open(os.path.join(a.outdir, f"gpu_types_{tag}_objectives.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["workload", "config", "F", "support_hash"])
        for w, (F, S) in objs.items():
            for i, (fv, sv) in enumerate(zip(F, S)):
                wr.writerow([w, i, repr(float(fv)), sv])
    print(f"wrote results/gpu_types_{tag}.json")
    print("DONE")


if __name__ == "__main__":
    main()
