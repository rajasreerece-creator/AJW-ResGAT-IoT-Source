"""Build every table from results/*/results.json, so reported numbers come from one source.
   python report.py results            (add --simulated for system-data runs)"""
import json, sys
from itertools import groupby
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.stats.multitest import multipletests

root = Path(sys.argv[1])
status = "SIMULATED (system data)" if "--simulated" in sys.argv else "MEASURED"
R = [json.loads(p.read_text()) for p in sorted(root.glob("*/results.json"))]
out = []
def compare(g, ref):
    A = {x["seed"]: x["macro_f1"] for x in g[ref]["runs"]}
    rows, ps = [], []
    for m, r in g.items():
        B = {x["seed"]: x["macro_f1"] for x in r["runs"]}
        seeds = sorted(set(A) & set(B))
        if m == ref or len(seeds) < 2:
            continue
        d = np.array([A[s] - B[s] for s in seeds])
        n = len(d)
        # Nadeau-Bengio correction: repeated splits overlap, so seeds are not independent
        se = np.sqrt((1 / n + r["n_test"] / r["n_train"]) * d.var(ddof=1))
        p = float(2 * stats.t.sf(abs(d.mean()) / se, n - 1)) if se > 0 else 1.0
        h = stats.t.ppf(0.975, n - 1) * se
        rows.append((m, d.mean(), d.mean() - h, d.mean() + h, p)); ps.append(p)
    if rows:
        adj = multipletests(ps, method="holm")[1]
        out.extend(["", f"{ref} minus comparator, macro-F1 (paired by split; corrected resampled t-test, Holm).", "",
                "| Comparator | Difference | 95% CI | Adjusted p |", "|---|---|---|---|"])
        out.extend([f"| {m} | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {q:.4f} |" for (m, d, lo, hi, _), q in zip(rows, adj)])

for (ds, protocol, task), g in groupby(R, key=lambda r: (r["dataset"], r["protocol"], r["task"])):
    g = {r["model"]: r for r in g}
    out += [f"## {status}: {ds}, {protocol} split, {task} classification",
            "Test-set F1, mean ± SD over seeds; per-split graphs.", "",
            "| Model | Seeds | Macro-F1 | Weighted-F1 |", "|---|---|---|---|"]
    for m, r in g.items():
        cell = []
        for key in ("macro_f1", "weighted_f1"):
            v = [x[key] for x in r["runs"]]
            cell.append(f"{np.mean(v):.4f} ± {np.std(v, ddof=1) if len(v) > 1 else 0:.4f}")
        out.append(f"| {m} | {len(r['runs'])} | {cell[0]} | {cell[1]} |")
    out += ["", f"{status}. Per-class F1, mean over seeds.", "",
            "| Model | " + " | ".join(next(iter(g.values()))["classes"]) + " |",
            "|---" * (len(next(iter(g.values()))["classes"]) + 1) + "|"]
    for m, r in g.items():
        out.append(f"| {m} | " + " | ".join(
            f"{np.mean([x['report'][c]['f1-score'] for x in r['runs']]):.4f}" for c in r["classes"]) + " |")
    out += ["", f"{status}. Efficiency, mean over seeds, on the machine that ran the code.", "",
            "| Model | Parameters | Train s | Graph build s | Inference ms/1000 flows |", "|---|---|---|---|---|"]
    for m, r in g.items():
        mean = lambda key: np.mean([x.get(key) or 0 for x in r["runs"]])
        params = r["runs"][0]["parameters"] or "n/a"
        out.append(f"| {m} | {params} | {mean('train_seconds'):.2f} | {mean('graph_build_seconds'):.2f} | "
                   f"{mean('inference_ms_per_1000_flows'):.2f} |")
    fig, ax = plt.subplots(figsize=(10, 4))
    v = [[x["macro_f1"] for x in r["runs"]] for r in g.values()]
    ax.bar(list(g), [np.mean(a) for a in v], yerr=[np.std(a, ddof=1) if len(a) > 1 else 0 for a in v])
    ax.set_title(f"{status}: {ds}, {protocol}, {task}; macro-F1, mean ± SD")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(root / f"{ds}_{protocol}_{task}_macro_f1.png", dpi=200); plt.close(fig)
    for ref in [m for m in g if m.startswith("ajw+")]:
        compare(g, ref)
    out.append("")

(root / "tables.md").write_text("\n".join(out))
print("\n".join(out))
