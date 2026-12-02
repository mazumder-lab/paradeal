"""Print Table 3 (Section 4.1, "Does a faster GPU help?") from
results/gpu_types_<gpu>.json (one file per GPU, written by gpu_types.py).

    python experiments/sec4_1_parallelism/make_table_gpu_types.py
    python experiments/sec4_1_parallelism/make_table_gpu_types.py --quick

Also prints how many configurations each GPU solves to the same support as the reference
GPU (L40S when present) and the relative objective differences. Writes
results/gpu_types_table.txt (or gpu_types_quick_table.txt).
"""
import argparse
import csv
import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["l40s", "h100", "h200", "b200"]
WL = [("four_way", "Table 2 workload"), ("crime_l0l2", "Crime, L0+L2"), ("crime_l1l2", "Crime, L1+L2")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--resdir", default=os.path.join(HERE, "results"))
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.resdir, "gpu_types_*.json")))
    files = [f for f in files if f.endswith("_quick.json") == a.quick]
    runs = {}
    for f in files:
        tag = os.path.basename(f)[len("gpu_types_"):-len(".json")].replace("_quick", "")
        runs[tag] = json.load(open(f))
    if not runs:
        raise SystemExit("no results/gpu_types_*.json files; run gpu_types.py first")
    tags = sorted(runs, key=lambda t: ORDER.index(t) if t in ORDER else 99)
    L = []
    P = L.append
    P(r"\textbf{GPU (memory)} & " + " & ".join(n for _, n in WL) + r" \\")
    for t in tags:
        r = runs[t]
        mem = r["info"]["gpu_memory_bytes"] / 1e9
        cells = []
        for w, _ in WL:
            v = r["workloads"].get(w)
            cells.append("--" if v is None else (f"{v['median_s']:.3f}" if w == "four_way" else f"{v['median_s']:.2f}"))
        P(f"{t.upper()} ({mem:.0f} GB) & " + " & ".join(cells) + r" \\")
    pk = []
    for w, _ in WL:
        vals = [runs[t]["workloads"][w]["peak_memory_bytes"] / 1e9 for t in tags if w in runs[t]["workloads"]]
        pk.append("--" if not vals else (f"{min(vals):.2f}--{max(vals):.2f} GB" if max(vals) - min(vals) > 0.005
                                          else f"{vals[0]:.2f} GB"))
    P("Peak memory used & " + " & ".join(pk) + r" \\")
    P("")
    # agreement across GPUs
    ref = "l40s" if "l40s" in tags else tags[0]
    suffix = "_quick" if a.quick else ""
    data = {}
    for t in tags:
        p = os.path.join(a.resdir, f"gpu_types_{t}{suffix}_objectives.csv")
        if os.path.exists(p):
            d = {}
            for row in csv.DictReader(open(p)):
                d.setdefault(row["workload"], ([], []))
                d[row["workload"]][0].append(float(row["F"]))
                d[row["workload"]][1].append(row["support_hash"])
            data[t] = d
    if len(data) > 1:
        P(f"\nAgreement with {ref.upper()}:")
        for t in tags:
            if t == ref or t not in data:
                continue
            for w, _ in WL:
                if w in data[t] and w in data.get(ref, {}):
                    F0, S0 = np.array(data[ref][w][0]), np.array(data[ref][w][1])
                    F1, S1 = np.array(data[t][w][0]), np.array(data[t][w][1])
                    rel = np.abs(F1 - F0) / np.minimum(F0, F1)
                    P(f"  {t.upper()} {w:<11} same support {int((S0 == S1).sum())}/{len(S0)}  "
                      f"median rel dF {np.median(rel):.1e}  max {rel.max():.1e}")
    txt = "\n".join(L)
    print(txt)
    open(os.path.join(a.resdir, f"gpu_types{suffix}_table.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
