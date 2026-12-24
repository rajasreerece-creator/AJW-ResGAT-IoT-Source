"""Tune and evaluate on the saved splits.
   python run.py --dataset nf-unsw-v2 --csv X.csv --model ajw --task multi
Models: ajw, onehop, uniform, noacw, noisw (graph); mlp, hgb (no topology)."""
import argparse, json, random, resource, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from acw import ACW
from baselines import make_baseline
from config import C
from data import CONFIGS, Preprocessor, load
from graph import build_graph
from model import AJWResGAT
from splits import SEEDS

GRAPH = ["ajw", "onehop", "uniform", "noacw", "noisw"]
BASE = ["gat", "egraphsage", "egraphsage_m", "eresgat", "elinegat"]
USES_ACW = ["ajw", "onehop", "noisw"]
NEURAL, TREE, TRAIN = C["search_neural"], C["search_hgb"], C["training"]

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)

def candidates(space, n):
    """Seeded random search: the same candidate list every time."""
    rng, out = np.random.default_rng(2026), []
    while len(out) < n:
        c = {k: v[rng.integers(len(v))] for k, v in space.items()}
        if c not in out:
            out.append(c)
    return out

class MLP(nn.Module):
    def __init__(self, f, k, hidden, drop):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(f, hidden), nn.ELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, hidden), nn.ELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, k))
    def forward(self, x):
        return self.net(x)

def fit_predict(name, hp, parts, k, seed, a):
    """parts: [(frame, X, y), ...]. Returns predictions for every part after train."""
    set_seed(seed)
    start = time.perf_counter()
    ytr = parts[0][2]
    w = len(ytr) / (k * np.maximum(np.bincount(ytr, minlength=k), 1))
    if name == "hgb":
        m = HistGradientBoostingClassifier(max_iter=a.trees, random_state=seed, early_stopping=False, **hp)
        m.fit(parts[0][1], ytr, sample_weight=w[ytr])
        fit_s = time.perf_counter() - start
        t = time.perf_counter()
        preds = [m.predict(p[1]) for p in parts[1:]]
        n = sum(len(p[2]) for p in parts[1:])
        return preds, dict(trees=a.trees, train_seconds=fit_s, parameters=None,
                           inference_ms_per_1000_flows=(time.perf_counter() - t) * 1e6 / n)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    weight = torch.tensor(w, dtype=torch.float32, device=dev)
    build_s = 0.0
    if name in GRAPH + BASE:
        t = time.perf_counter()
        if name in GRAPH:
            gs = [build_graph(d, x, y, a.cfg, name, seed=seed, acw=a.acw).to(dev) for d, x, y in parts]
            model = AJWResGAT(gs[0].x.size(1), k, hidden=hp["hidden"], in_drop=hp["drop"], attn_drop=hp["drop"]).to(dev)
        else:           # baselines need one-hop messages only
            gs = [build_graph(d, x, y, a.cfg, "noacw", max_two_hop=0, seed=seed).to(dev) for d, x, y in parts]
            model = make_baseline(name, gs[0].x.size(1), k, hp["hidden"], hp["drop"]).to(dev)
        build_s = time.perf_counter() - t
        ys = [g.y for g in gs]
        def logits(i, b, h):
            return model.classify(gs[i], h, b)
        encode = lambda i: model.encode(gs[i])
    else:
        xs = [torch.tensor(p[1], device=dev) for p in parts]
        ys = [torch.tensor(p[2], device=dev) for p in parts]
        model = MLP(xs[0].size(1), k, hp["hidden"], hp["drop"]).to(dev)
        def logits(i, b, h):
            return model(xs[i][b])
        encode = lambda i: None

    @torch.no_grad()
    def predict(i):
        model.eval()
        h = encode(i)
        ids = torch.arange(len(ys[i]), device=dev)
        return torch.cat([logits(i, b, h).argmax(1) for b in ids.split(a.batch_size)]).cpu().numpy()

    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=TRAIN["lr_factor"], patience=TRAIN["lr_patience"])
    best, state, wait = -1.0, None, 0
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_train = time.perf_counter()
    for epoch in range(a.epochs):
        model.train()
        for b in torch.randperm(len(ys[0]), device=dev).split(a.batch_size):
            opt.zero_grad()
            F.cross_entropy(logits(0, b, encode(0)), ys[0][b], weight=weight).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN["grad_clip"])
            opt.step()
        score = f1_score(parts[1][2], predict(1), average="macro", zero_division=0)
        sch.step(score)
        if score > best:
            best, wait = score, 0
            state = {n: v.detach().clone() for n, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= a.patience:
                break
    train_s = time.perf_counter() - t_train
    model.load_state_dict(state)
    t = time.perf_counter()
    preds = [predict(i) for i in range(1, len(parts))]
    n = sum(len(p[2]) for p in parts[1:])
    return preds, dict(epochs_run=epoch + 1, train_seconds=train_s, graph_build_seconds=build_s,
        inference_ms_per_1000_flows=(time.perf_counter() - t) * 1e6 / n,
        parameters=sum(p.numel() for p in model.parameters()),
        peak_gpu_mb=torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=CONFIGS, required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", choices=GRAPH + BASE + ["mlp", "hgb"], required=True)
    ap.add_argument("--acw", choices=list(ACW), help="required for ajw, onehop, noisw")
    ap.add_argument("--protocol", choices=["stratified", "disjoint"], default="stratified")
    ap.add_argument("--task", choices=["binary", "multi"], default="multi")
    ap.add_argument("--trials", type=int, default=TRAIN["trials"], help="tuning budget, same for every model")
    ap.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    ap.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    ap.add_argument("--patience", type=int, default=TRAIN["patience"])
    ap.add_argument("--trees", type=int, default=TRAIN["trees"])
    ap.add_argument("--batch-size", type=int, default=TRAIN["batch_size"])
    ap.add_argument("--splits", type=Path, default=Path("splits"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    a = ap.parse_args()
    if a.model in USES_ACW:
        if not a.acw:
            ap.error("--acw is required for this model")
    else:
        a.acw = None
    split_dir = a.splits / f"{a.dataset}_{a.protocol}"
    name = a.model + (f"+{a.acw}" if a.acw else "")
    meta = json.loads((split_dir / "split_report.json").read_text())
    idx = np.load(split_dir / "indices.npz")
    df, a.cfg = load(a.csv, a.dataset, meta["frac"])
    df = df.set_index("_row", drop=False)
    label = a.cfg["binary" if a.task == "binary" else "multi"]
    classes = sorted(df[label].astype(str).unique())
    lut, k = {c: i for i, c in enumerate(classes)}, len(classes)

    def prepare(keys):
        frames = [df.loc[idx[x]].reset_index(drop=True) for x in keys]
        pre = Preprocessor(a.cfg).fit(frames[0])          # training rows only
        return [(d, pre.transform(d), d[label].astype(str).map(lut).to_numpy()) for d in frames]

    out = a.out / f"{a.dataset}_{a.protocol}_{a.task}_{name}"
    out.mkdir(parents=True, exist_ok=True)
    dev_parts, trials, t0 = prepare(["dev_train", "dev_val"]), [], time.perf_counter()
    for i, hp in enumerate(candidates(TREE if a.model == "hgb" else NEURAL, a.trials)):
        (pred,), _ = fit_predict(a.model, hp, dev_parts, k, 2026, a)
        score = f1_score(dev_parts[1][2], pred, average="macro", zero_division=0)
        trials.append(dict(hp=hp, val_macro_f1=score))
        print(f"trial {i + 1}/{a.trials} val_macro_f1={score:.4f} {hp}", flush=True)
    best = max(trials, key=lambda t: t["val_macro_f1"])["hp"]
    (out / "tuning.json").write_text(json.dumps(dict(
        config=C, budget_trials=a.trials, max_epochs=a.epochs, patience=a.patience, trees=a.trees,
        tuning_seconds=time.perf_counter() - t0, selected=best, trials=trials), indent=2, default=float))

    runs = []
    for s in a.seeds:
        parts = prepare([f"s{s}_{n}" for n in ("train", "val", "test")])
        t = time.perf_counter()
        (_, pred), info = fit_predict(a.model, best, parts, k, s, a)
        info["process_peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        y = parts[2][2]
        np.savez(out / f"pred_seed{s}.npz", row=parts[2][0]["_row"].to_numpy(), y=y, pred=pred)
        runs.append(dict(seed=s, seconds=time.perf_counter() - t, **info,
            macro_f1=f1_score(y, pred, average="macro", zero_division=0),
            weighted_f1=f1_score(y, pred, average="weighted", zero_division=0),
            report=classification_report(y, pred, labels=range(k), target_names=classes,
                                         output_dict=True, zero_division=0),
            confusion_matrix=confusion_matrix(y, pred, labels=range(k)).tolist()))
        (out / "results.json").write_text(json.dumps(dict(
            dataset=a.dataset, protocol=a.protocol, task=a.task, model=name, classes=classes,
            n_train=len(parts[0][2]), n_test=len(y), runs=runs), indent=2))
        print(f"seed {s} test_macro_f1={runs[-1]['macro_f1']:.4f}", flush=True)

if __name__ == "__main__":
    main()
