"""Build the six datasets of Section 5 of the paper (Table 8; construction in Appendix K).

    python build_datasets.py [names ...] [--raw DIR] [--out DIR]
    names: airquality crime diabetes crime_poly nhanes weather   (default: all six)

Neighbor-feature datasets (Table 9):
    diabetes    47 base features -> pairwise interactions (1,128) -> 250 nearest neighbors over all
                101,766 rows -> p = 1,128 * 251 = 283,128;         train 2,500 / test 1,000
    crime       122 base features (mean-imputed) -> interactions (7,503) -> 10 nearest neighbors
                -> p = 7,503 * 11 = 82,533;                       train 1,500 / test 250
    airquality  12 base features (y = temperature T) -> 15 nearest neighbors (192) -> interactions
                -> p = 192 + 192*191/2 = 18,528;                  train 1,000 / test 1,000
Polynomial datasets (Table 15): base features -> normal scores -> products of 1, 2 or 3
distinct base features.
    crime_poly  the crime base features and rows; all 122 + 7,381 + 295,240 = 302,743 products
    nhanes      NHANES 2015-16 and 2017-18 adults, y = mean systolic BP; 52 base features, all
                23,478 products;                                  train 2,500 / test 1,000
    weather     Huber weather prediction data, y = next-day Basel temperature anomaly; 128 base
                features, 100,000 of the 349,632 products drawn at random (seed 0);
                train = first 2,500 days, 30-day gap, test = remaining 1,123 days

"Interactions" are the original columns plus every product x_i x_j with i < j (no squares).
Neighbors are found in the z-scored base features over every row of the dataset, excluding the
row itself; each neighbor contributes its full feature block, closest first. Every column of the
training X then has mean 0 and L2 norm 1 (columns constant on the training rows are set to 0),
the test X gets the training transformation, and y is centered with the training mean.

Outputs in --out: <name>.pt (X_train, y_train, X_test, y_test, y_mean), <name>.json, and the raw
binaries read by competitors/baselines.R (<name>_Xtrain_colmajor.f32, <name>_ytrain.f32,
<name>_dims.json). Diabetes needs about 40 GB of memory; run through slurm/build_data.sbatch.

The build follows the procedure in Appendix K of the paper and is deterministic (seed 0).
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import comb, ndtri
from scipy.stats import rankdata
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import common  # noqa: E402

SEED = 0
RAW = common.RAW
OUT = common.DATA


# ------------------------------------------------------------------ shared steps

def zscore(B):
    sd = B.std(axis=0)
    sd[sd == 0] = 1.0
    return (B - B.mean(axis=0)) / sd


def interactions(Z):
    """[Z, Z_i * Z_j for i < j], row-wise."""
    p = Z.shape[1]
    iu, ju = np.triu_indices(p, k=1)
    return np.hstack([Z, Z[:, iu] * Z[:, ju]]).astype(np.float32)


def neighbors(Zall, rows, h):
    nn = NearestNeighbors(n_neighbors=h + 1).fit(Zall)
    _, idx = nn.kneighbors(Zall[rows])
    out = np.empty((len(rows), h), dtype=np.int64)
    for r, (row, cand) in enumerate(zip(rows, idx)):
        cand = cand[cand != row][:h]          # drop the row itself (ties can reorder it)
        out[r] = cand
    return out


def split_rows(n_all, n_train, n_test, valid=None):
    rng = np.random.default_rng(SEED)
    pool = np.arange(n_all) if valid is None else np.flatnonzero(valid)
    pick = rng.choice(pool, size=n_train + n_test, replace=False)
    return pick[:n_train], pick[n_train:]


def standardize_train_test(Xtr, Xte, eps=1e-12):
    """Training columns to mean 0 and L2 norm 1, in place; the test set gets the same map."""
    mean = Xtr.mean(axis=0, dtype=np.float64).astype(np.float32)
    Xtr -= mean
    Xte -= mean
    norm = np.sqrt((Xtr.astype(np.float64) ** 2).sum(axis=0)).astype(np.float32)
    const = norm < eps
    norm[const] = 1.0
    Xtr /= norm
    Xte /= norm
    Xtr[:, const] = 0.0
    Xte[:, const] = 0.0
    return int(const.sum())


def assert_standardized(Xtr, const_cols, tol=1e-3):
    m = np.abs(Xtr.mean(axis=0)).max()
    nrm = np.sqrt((Xtr.astype(np.float64) ** 2).sum(axis=0))
    live = nrm > 0
    assert m < tol, f"train column mean {m}"
    assert np.abs(nrm[live] - 1).max() < tol, "train column norms not 1"
    assert (~live).sum() == const_cols


def save(name, Xtr, ytr, Xte, yte, info, r_export=True):
    const = standardize_train_test(Xtr, Xte)
    assert_standardized(Xtr, const)
    y_mean = float(ytr.mean())
    OUT.mkdir(parents=True, exist_ok=True)
    ytr_c = (ytr - y_mean).astype(np.float32)
    torch.save({"X_train": torch.from_numpy(Xtr), "y_train": torch.from_numpy(ytr_c),
                "X_test": torch.from_numpy(Xte), "y_test": torch.from_numpy((yte - y_mean).astype(np.float32)),
                "y_mean": y_mean}, OUT / f"{name}.pt")
    info = {"name": name, "n_train": Xtr.shape[0], "n_test": Xte.shape[0], "p": Xtr.shape[1],
            "constant_train_columns": const, **info}
    json.dump(info, open(OUT / f"{name}.json", "w"), indent=1)
    if r_export:                                   # raw binaries for competitors/baselines.R
        Xtr.T.copy().tofile(OUT / f"{name}_Xtrain_colmajor.f32")
        ytr_c.tofile(OUT / f"{name}_ytrain.f32")
        json.dump({"n": Xtr.shape[0], "p": Xtr.shape[1]}, open(OUT / f"{name}_dims.json", "w"))
    print(json.dumps(info), flush=True)


# ------------------------------------------------------------------ neighbor-feature datasets

def crime_base():
    names = [l.split()[1] for l in open(RAW / "crime" / "communities.names") if l.startswith("@attribute")]
    df = pd.read_csv(RAW / "crime" / "communities.data", header=None, names=names, na_values="?")
    y = df["ViolentCrimesPerPop"].to_numpy(np.float64)
    f = df.drop(columns=["state", "county", "community", "communityname", "fold", "ViolentCrimesPerPop"])
    f = f.fillna(f.mean())                         # mean imputation
    assert f.shape[1] == 122
    tr, te = split_rows(len(df), 1500, 250)
    return f, y, tr, te


def diabetes(r_export=True):
    df = pd.read_csv(RAW / "diabetes" / "diabetic_data.csv", na_values="?", low_memory=False)
    y = df["time_in_hospital"].to_numpy(np.float64)
    f = df.drop(columns=["encounter_id", "patient_nbr", "time_in_hospital"])
    for c in f.columns:                            # every column stays one feature: 47 in the end
        if f[c].dtype == object:
            f[c] = f[c].astype("category").cat.codes    # sorted levels; missing -> -1
    f = f.fillna(f.mean())
    assert f.shape[1] == 47
    Z = zscore(f.to_numpy(np.float64))
    tr, te = split_rows(len(df), 2500, 1000)
    H = 250
    blocks = []
    for rows in (tr, te):
        nb = neighbors(Z, rows, H)
        X = np.empty((len(rows), 1128 * (H + 1)), dtype=np.float32)
        X[:, :1128] = interactions(Z[rows])
        for j in range(H):
            X[:, 1128 * (j + 1):1128 * (j + 2)] = interactions(Z[nb[:, j]])
        blocks.append(X)
    save("diabetes", blocks[0], y[tr], blocks[1], y[te],
         {"base_p": 47, "interactions_p": 1128, "h": H, "neighbor_pool": len(df), "y": "time_in_hospital"},
         r_export)


def crime(r_export=True):
    f, y, tr, te = crime_base()
    Z = zscore(f.to_numpy(np.float64))
    I = interactions(Z)                            # 7,503 for every row
    H = 10
    blocks = []
    for rows in (tr, te):
        nb = neighbors(Z, rows, H)
        blocks.append(np.hstack([I[rows]] + [I[nb[:, j]] for j in range(H)]))
    save("crime", blocks[0], y[tr], blocks[1], y[te],
         {"base_p": 122, "interactions_p": 7503, "h": H, "neighbor_pool": len(f), "y": "ViolentCrimesPerPop"},
         r_export)


def airquality(r_export=True):
    df = pd.read_csv(RAW / "airquality" / "AirQualityUCI.csv", sep=";", decimal=",")
    df = df.dropna(how="all", axis=1).dropna(how="all", axis=0)
    df = df.drop(columns=["Date", "Time"]).astype(float).replace(-200.0, np.nan)   # -200 = missing
    valid_y = df["T"].notna().to_numpy()
    y = df["T"].to_numpy(np.float64)
    f = df.drop(columns=["T"])
    f = f.fillna(f.mean())
    assert f.shape[1] == 12
    Z = zscore(f.to_numpy(np.float64))
    tr, te = split_rows(len(df), 1000, 1000, valid=valid_y)
    H = 15
    blocks = []
    for rows in (tr, te):
        nb = neighbors(Z, rows, H)
        K = np.hstack([Z[rows]] + [Z[nb[:, j]] for j in range(H)])   # 192 columns
        blocks.append(interactions(K))                               # 18,528 columns
    save("airquality", blocks[0], y[tr], blocks[1], y[te],
         {"base_p": 12, "knn_p": 192, "h": H, "neighbor_pool": len(df), "y": "T (temperature)"}, r_export)


# ------------------------------------------------------------------ polynomial datasets

def normal_scores(B):
    """Each column replaced by Phi^{-1}((rank - 1/2) / n): Gaussian marginals, same order."""
    n = B.shape[0]
    return ndtri((rankdata(B, axis=0) - 0.5) / n)


def partial_whiten(Z, alpha, fit_rows=None, ridge=1e-3):
    """Z (z-scored) times R^(-alpha/2), R the correlation of Z on fit_rows; unit variance after.
    The paper uses alpha = 0 (no whitening). The step is kept because its floating-point
    rounding is part of the paper's datasets, which this build reproduces bitwise."""
    F = Z if fit_rows is None else Z[fit_rows]
    sd = F.std(axis=0)
    live = sd > 0
    R = np.corrcoef(F[:, live], rowvar=False)
    lam, V = np.linalg.eigh(R)
    lam = np.clip(lam, 0.0, None)
    W = (V * (lam + ridge) ** (-alpha / 2)) @ V.T
    out = np.zeros_like(Z)
    out[:, live] = Z[:, live] @ W
    out[:, live] = zscore(out[:, live])
    return out


def draw_terms(q, degree, p, seed=0):
    """Index tuples of the product columns: all q main effects, then p - q products of 2..degree
    distinct base columns drawn without replacement (all of them if there are fewer)."""
    total = sum(int(comb(q, d, exact=True)) for d in range(2, degree + 1))
    rng = np.random.default_rng(seed)
    need = total if p is None else max(0, min(p - q, total))
    assert total <= 5_000_000
    pool = [c for d in range(2, degree + 1) for c in itertools.combinations(range(q), d)]
    pick = rng.choice(len(pool), size=need, replace=False)
    rest = [pool[i] for i in np.sort(pick)]
    return [(j,) for j in range(q)] + rest


def expand(Z, terms, chunk=4096):
    """Columns prod_{j in t} Z[:, j] for each term t, as float32."""
    X = np.empty((Z.shape[0], len(terms)), dtype=np.float32)
    for a in range(0, len(terms), chunk):
        for c, t in enumerate(terms[a:a + chunk], start=a):
            col = Z[:, t[0]].copy()
            for j in t[1:]:
                col *= Z[:, j]
            X[:, c] = col
    return X


def drop_near_copies(B, names, fit, max_corr=0.95):
    """Greedy, in column order: drop a base column whose |corr| with a kept one exceeds max_corr."""
    R = np.abs(np.corrcoef(B[fit], rowvar=False))
    kept, dropped = [], []
    for j in range(B.shape[1]):
        hit = [i for i in kept if R[i, j] > max_corr]
        (dropped.append((names[j], names[hit[0]], round(float(R[hit[0], j]), 3))) if hit else kept.append(j))
    return kept, dropped


# Weather prediction dataset (Huber et al., Zenodo 4770937, CC BY 4.0): 18 European cities, daily,
# 2000-2010. Target: next-day temp_mean anomaly in Basel (its own columns are left out). Features:
# same-day values of the other cities, each a standardized anomaly with a day-of-year mean and
# standard deviation (3 annual harmonics, fit on training days); temp_min/temp_max become the
# daily range; precipitation is log1p-transformed.

def harmonics(doy, K=3):
    w = 2 * np.pi * doy / 365.25
    return np.column_stack([np.ones_like(w)] + [f(k * w) for k in range(1, K + 1) for f in (np.sin, np.cos)])


def deseason(x, H, fit):
    """(x - m(doy)) / s(doy); m and s^2 regressions on the harmonics H over the rows fit."""
    r = x - H @ np.linalg.lstsq(H[fit], x[fit], rcond=None)[0]
    s2 = H @ np.linalg.lstsq(H[fit], r[fit] ** 2, rcond=None)[0]
    return r / np.sqrt(np.maximum(s2, 0.05 * np.mean(r[fit] ** 2)))


def base_weather(n_train=2500, gap=30, target="BASEL"):
    df = pd.read_csv(RAW / "weather_huber" / "weather_prediction_dataset.csv")
    doy = pd.to_datetime(df["DATE"].astype(str), format="%Y%m%d").dt.dayofyear.to_numpy(float)
    n = len(df) - 1                                # day t features, day t+1 target
    tr, te = np.arange(n_train), np.arange(n_train + gap, n)
    H, H1 = harmonics(doy[:n]), harmonics(doy[1:])
    y = deseason(df[f"{target}_temp_mean"].to_numpy(float)[1:], H1, tr)
    cols, names = [], []
    for c in dict.fromkeys("DE_BILT" if c.startswith("DE_BILT") else c.split("_")[0]
                           for c in df.columns if c not in ("DATE", "MONTH")):
        if c == target:
            continue
        has = {v[len(c) + 1:] for v in df.columns if v.startswith(c + "_")}
        for v in sorted(has - {"temp_min", "temp_max"}):
            x = df[f"{c}_{v}"].to_numpy(float)
            cols.append(np.log1p(x) if v == "precipitation" else x); names.append(f"{c}_{v}")
        if "temp_max" in has:                      # daily range; Budapest has no temp_min
            lo = df[f"{c}_temp_min"] if "temp_min" in has else df[f"{c}_temp_mean"]
            cols.append((df[f"{c}_temp_max"] - lo).to_numpy(float)); names.append(f"{c}_temp_range")
    B = np.column_stack([deseason(x[:n], H, tr) for x in cols])
    kept, dropped = drop_near_copies(B, names, tr)
    B, names = B[:, kept], [names[j] for j in kept]
    print(json.dumps({"weather_dropped_gt_0.95": dropped, "q": len(names)}), flush=True)
    return B, names, y, tr, te


# NHANES 2015-16 (_I) and 2017-18 (_J), CDC, public domain. Adults (age >= 20) with a systolic
# reading. Target: mean of BPXSY1-3. Features: exam and lab values in conventional units, without
# derived columns. Listed so that the column kept from a near-copy pair is the first one. Filters,
# in order: more than 30% missing; more than 30% below the detection limit (the ...LC flags) or at
# the most common value; complete cases; log1p where skewness > 2; near-copies above 0.95.
# Random split (2,500 train, 1,000 test, seed 0).

NHANES_SPEC = {                     # file: [(variable, name, detection-limit flag or None)]
    "DEMO": [("RIDAGEYR", "age", None), ("RIAGENDR", "male", None)],
    "BMX": [("BMXWT", "weight", None), ("BMXHT", "height", None), ("BMXWAIST", "waist", None),
            ("BMXHIP", "hip", None), ("BMXARMC", "arm_circ", None), ("BMXARML", "arm_length", None),
            ("BMXLEG", "leg_length", None)],
    "CBC": [("LBXWBCSI", "wbc", None), ("LBXLYPCT", "lymph_pct", None), ("LBXMOPCT", "mono_pct", None),
            ("LBXNEPCT", "neut_pct", None), ("LBXEOPCT", "eos_pct", None), ("LBXHGB", "hemoglobin", None),
            ("LBXRBCSI", "rbc", None), ("LBXHCT", "hematocrit", None), ("LBXMCVSI", "mcv", None),
            ("LBXMCHSI", "mch", None), ("LBXMC", "mchc", None), ("LBXRDW", "rdw", None),
            ("LBXPLTSI", "platelets", None), ("LBXMPSI", "mpv", None)],
    "BIOPRO": [("LBXSAL", "albumin", None), ("LBXSAPSI", "alp", None), ("LBXSASSI", "ast", None),
               ("LBXSATSI", "alt", "LBDSATLC"), ("LBXSC3SI", "bicarbonate", None), ("LBXSBU", "bun", None),
               ("LBXSCLSI", "chloride", None), ("LBXSCK", "cpk", None), ("LBXSCR", "creatinine", None),
               ("LBXSGL", "glucose", None), ("LBXSGTSI", "ggt", "LBDSGTLC"), ("LBXSIR", "iron", None),
               ("LBXSLDSI", "ldh", None), ("LBXSPH", "phosphorus", None), ("LBXSKSI", "potassium", None),
               ("LBXSNASI", "sodium", None), ("LBXSTB", "bilirubin", "LBDSTBLC"), ("LBXSCA", "calcium", None),
               ("LBXSCH", "cholesterol", None), ("LBXSTP", "total_protein", None),
               ("LBXSTR", "triglycerides", None), ("LBXSUA", "uric_acid", None)],
    "GHB": [("LBXGH", "hba1c", None)],
    "HDL": [("LBDHDD", "hdl", None)],
    "HSCRP": [("LBXHSCRP", "crp", "LBDHRPLC")],
    "PBCD": [("LBXBPB", "lead", "LBDBPBLC"), ("LBXBCD", "cadmium", "LBDBCDLC"), ("LBXTHG", "mercury", "LBDTHGLC"),
             ("LBXBSE", "selenium", "LBDBSELC"), ("LBXBMN", "manganese", "LBDBMNLC")],
    "COT": [("LBXCOT", "cotinine", "LBDCOTLC"), ("LBXHCT", "hydroxycotinine", "LBDHCTLC")],
    "ALB_CR": [("URXUMA", "urine_albumin", "URDUMALC"), ("URXUCR", "urine_creatinine", "URDUCRLC")],
}


def base_nhanes(n_train=2500, n_test=1000, max_missing=0.30, max_lod=0.30, max_mode=0.30):
    parts = []
    for s in "IJ":
        bp = pd.read_sas(RAW / "nhanes" / f"BPX_{s}.xpt")
        df = pd.DataFrame({"SEQN": bp.SEQN, "sbp": bp[["BPXSY1", "BPXSY2", "BPXSY3"]].mean(axis=1), "cycle": s})
        for f, spec in NHANES_SPEC.items():
            t = pd.read_sas(RAW / "nhanes" / f"{f}_{s}.xpt").set_index("SEQN")
            for v, name, flag in spec:
                df[name] = df.SEQN.map(t[v]) if v in t else np.nan
                if flag is not None and flag in t:
                    df[f"lc_{name}"] = df.SEQN.map(t[flag])
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    df = df[df.SEQN.notna() & df.sbp.notna() & (df.age >= 20)]
    df["male"] = (df.male == 1).astype(float)
    names = [name for spec in NHANES_SPEC.values() for _, name, _ in spec]
    drop = {}
    for name in names:
        x = df[name]
        miss = float(x.isna().mean())
        lc = df.get(f"lc_{name}")
        below = float((lc[x.notna()] == 1).mean()) if lc is not None else 0.0
        mode = float(x.value_counts(normalize=True).iloc[0]) if x.notna().any() else 1.0
        if miss > max_missing:
            drop[name] = f"missing {miss:.2f}"
        elif below > max_lod:
            drop[name] = f"below detection limit {below:.2f}"
        elif mode > max_mode and name != "male":
            drop[name] = f"most common value {mode:.2f}"
    names = [n for n in names if n not in drop]
    df = df.dropna(subset=names)
    B = df[names].to_numpy(np.float64)
    skew = pd.DataFrame(B).skew().to_numpy()
    for j, sk in enumerate(skew):
        if sk > 2:
            B[:, j] = np.log1p(B[:, j])
    if len(df) < n_train + n_test:
        n_train = int(0.7 * len(df)); n_test = len(df) - n_train
    tr, te = split_rows(len(df), n_train, n_test)
    kept, dropped = drop_near_copies(B, names, tr)
    B, names = B[:, kept], [names[j] for j in kept]
    print(json.dumps({"nhanes_dropped_filters": drop, "nhanes_dropped_gt_0.95": dropped, "q": len(names)}), flush=True)
    return B, names, df["sbp"].to_numpy(np.float64), tr, te


def base_crime_poly():
    f, y, tr, te = crime_base()
    return f.to_numpy(np.float64), list(f.columns), y, tr, te


POLY = {  # name: (base features, degree, number of columns p; None = all products)
    "crime_poly": (base_crime_poly, 3, None),
    "nhanes": (base_nhanes, 3, None),
    "weather": (base_weather, 3, 100_000),
}


def poly(name, r_export=True, alpha=0.0):
    base, degree, p = POLY[name]
    B, names, y, tr, te = base()
    rows = np.concatenate([tr, te])
    terms = draw_terms(B.shape[1], degree, p, SEED)
    Z = normal_scores(B[rows])                     # ranks over the train + test rows, without y
    Z = partial_whiten(zscore(Z), alpha, np.arange(len(tr)))
    X = expand(Z, terms)
    Xtr, Xte = X[:len(tr)].copy(), X[len(tr):].copy()
    del X
    save(name, Xtr, y[tr], Xte, y[te],
         {"base_p": B.shape[1], "degree": degree, "alpha": alpha, "normal_scores": True, "seed": SEED,
          "p_drawn": len(terms), "y": "as the base dataset"}, r_export)
    json.dump({"base_names": names, "terms": [list(map(int, t)) for t in terms]},
              open(OUT / f"{name}_terms.json", "w"))


ALL = ["airquality", "crime", "diabetes", "crime_poly", "nhanes", "weather"]


def main():
    global RAW, OUT
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("names", nargs="*", help="datasets to build: " + " ".join(ALL) + " (default: all)")
    ap.add_argument("--raw", default=str(RAW), help="directory of the raw downloads (datasets/download.sh)")
    ap.add_argument("--out", default=str(OUT), help="output directory (default $PARADEAL_DATA or <repo>/data)")
    ap.add_argument("--no-r-export", action="store_true", help="do not write the raw binaries for R")
    a = ap.parse_args()
    RAW, OUT = Path(a.raw), Path(a.out)
    bad = set(a.names) - set(ALL)
    if bad:
        ap.error(f"unknown datasets {sorted(bad)}; choose from {ALL}")
    for name in a.names or ALL:
        if name in POLY:
            poly(name, not a.no_r_export)
        else:
            globals()[name](not a.no_r_export)


if __name__ == "__main__":
    main()
