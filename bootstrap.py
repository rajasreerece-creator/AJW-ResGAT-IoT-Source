"""Paired, class-stratified bootstrap on saved predictions, separately for each seed.
   python bootstrap.py results/<run_A> results/<run_B>
Gives 95% CIs for the macro-F1 difference (A - B) and each class's F1 for A and B."""
import json, sys
from pathlib import Path
import numpy as np

def f1(cm):
    """cm: [reps, true, pred]."""
    tp = np.einsum("bii->bi", cm)
    return 2 * tp / np.maximum(cm.sum(1) + cm.sum(2), 1)

def paired_bootstrap(y, pa, pb, k, reps=10000, seed=42):
    """Resampling rows within a true class equals multinomial draws of (pred_a, pred_b) pairs."""
    rng = np.random.default_rng(seed)
    a, b = np.zeros((reps, k, k)), np.zeros((reps, k, k))
    for c in range(k):
        m = y == c
        if not m.any():
            continue
        joint = np.bincount(pa[m] * k + pb[m], minlength=k * k)
        s = rng.multinomial(m.sum(), joint / m.sum(), reps).reshape(reps, k, k)
        a[:, c], b[:, c] = s.sum(2), s.sum(1)
    fa, fb = f1(a), f1(b)
    present = np.bincount(np.concatenate([y, pa, pb]), minlength=k) > 0
    ci = lambda v: np.percentile(v, [2.5, 97.5], axis=0).T.tolist()
    return dict(macro_f1_difference_ci=ci(fa[:, present].mean(1) - fb[:, present].mean(1)),
                per_class_f1_ci_a=ci(fa), per_class_f1_ci_b=ci(fb),
                support=np.bincount(y, minlength=k).tolist())

if __name__ == "__main__":
    A, B = map(Path, sys.argv[1:3])
    meta = json.loads((A / "results.json").read_text())
    out = dict(run_a=A.name, run_b=B.name, classes=meta["classes"], seeds={})
    for p in sorted(A.glob("pred_seed*.npz")):
        x, z = np.load(p), np.load(B / p.name)
        assert np.array_equal(x["row"], z["row"]), "runs used different test rows"
        out["seeds"][p.stem.split("seed")[1]] = paired_bootstrap(x["y"], x["pred"], z["pred"], len(meta["classes"]))
    (A / f"bootstrap_vs_{B.name}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
