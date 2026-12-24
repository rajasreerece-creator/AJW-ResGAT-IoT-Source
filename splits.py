"""Create and save the splits that EVERY model reads.
   python splits.py --dataset nf-unsw-v2 --csv NF-UNSW-NB15-v2.csv
A development set (10%) is held out first and used only for hyperparameter tuning.
The other 90% is split 70/15/15 (stratified) once per seed."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from config import C
from data import CONFIGS, load, split

SEEDS = C["seeds"]
DEV, DSEED, RATIOS = C["split"]["development_fraction"], C["split"]["development_seed"], C["split"]["ratios"]

def disjoint_split(df, cfg, seed, ratios):
    """Partition IP addresses by `ratios`; keep only flows with both ends in one partition."""
    ips = pd.unique(pd.concat([df[cfg["src"]], df[cfg["dst"]]]))
    ips = np.random.default_rng(seed).permutation(ips)
    cuts = np.round(np.cumsum(ratios)[:-1] * len(ips)).astype(int)
    out = []
    for group in np.split(ips, cuts):
        keep = df[cfg["src"]].isin(group) & df[cfg["dst"]].isin(group)
        out.append(df[keep].reset_index(drop=True))
    return out

def stats(parts, cfg):
    tr, va, te = parts
    ips = lambda d: set(d[cfg["src"]]) | set(d[cfg["dst"]])
    seen, test = ips(tr), ips(te)
    both = te[cfg["src"]].isin(seen) & te[cfg["dst"]].isin(seen)
    # feature-identical flows across splits (ignores addresses, dropped columns and row id)
    skip = set(cfg["drop"] + [cfg["src"], cfg["dst"], "_row", "y_bin", "y_multi", cfg["binary"], cfg["multi"]])
    cols = [c for c in tr.columns if c not in skip]
    h = lambda d: pd.util.hash_pandas_object(d[cols], index=False)
    peak = {}
    for n, d in zip(("train", "val", "test"), parts):
        peak[n] = int(pd.concat([d[cfg["src"]], d[cfg["dst"]]]).value_counts().max())
    return dict(train=len(tr), val=len(va), test=len(te),
                test_endpoints_seen_in_train_pct=100 * len(test & seen) / len(test),
                test_flows_with_both_endpoints_seen_pct=100 * float(both.mean()),
                peak_flow_degree=peak,
                test_rows_feature_identical_to_train=int(h(te).isin(set(h(tr))).sum()))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=CONFIGS, required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--frac", type=float)
    ap.add_argument("--protocol", choices=["stratified", "disjoint"], default="stratified")
    ap.add_argument("--out", type=Path, default=Path("splits"))
    a = ap.parse_args()
    df, cfg = load(a.csv, a.dataset, a.frac)
    if a.protocol == "stratified":
        main, dev = train_test_split(df, test_size=DEV, stratify=df[cfg["multi"]], random_state=DSEED)
        dtr, dva = train_test_split(dev, test_size=0.20, stratify=dev[cfg["multi"]], random_state=DSEED)
    else:                       # development IPs are removed first, so tuning never sees test hosts
        ips = pd.unique(pd.concat([df[cfg["src"]], df[cfg["dst"]]]))
        dev_ips = np.random.default_rng(DSEED).choice(ips, max(2, round(DEV * len(ips))), replace=False)
        ins, ind = df[cfg["src"]].isin(dev_ips), df[cfg["dst"]].isin(dev_ips)
        main, dev = df[~ins & ~ind], df[ins & ind]
        dtr, dva = disjoint_split(dev, cfg, DSEED, [0.8, 0.2])
        if len(dtr) == 0 or len(dva) == 0:
            raise SystemExit("Disjoint development set is empty: too few host-to-host flows.")
    arrays = {"dev_train": dtr["_row"].to_numpy(), "dev_val": dva["_row"].to_numpy()}
    report = dict(dataset=a.dataset, frac=a.frac or cfg["frac"], **cfg["counts"], development_flows=len(dev), protocol=a.protocol,
                  dev_dropped_flows=len(df) - len(main) - len(dev), seeds={})
    with open(a.csv, "rb") as f:
        report["csv_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    for s in SEEDS:
        pool = main.reset_index(drop=True)
        parts = split(pool, cfg, s) if a.protocol == "stratified" else disjoint_split(pool, cfg, s, RATIOS)
        if min(map(len, parts)) == 0:
            raise SystemExit(f"seed {s}: empty partition")
        for n, d in zip(("train", "val", "test"), parts):
            arrays[f"s{s}_{n}"] = d["_row"].to_numpy()
        report["seeds"][s] = dict(stats(parts, cfg),
            flows_dropped=len(pool) - sum(map(len, parts)),
            class_counts={n: d[cfg["multi"]].astype(str).value_counts().to_dict()
                          for n, d in zip(("train", "val", "test"), parts)})
    out = a.out / f"{a.dataset}_{a.protocol}"
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "indices.npz", **arrays)
    (out / "split_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
