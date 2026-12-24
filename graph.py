"""Per-split multigraph construction with ACW."""
from dataclasses import dataclass, fields
import numpy as np, pandas as pd, torch
from acw import ACW
from config import C

@dataclass
class Graph:
    x: torch.Tensor          # flow features [E, F]
    src: torch.Tensor
    dst: torch.Tensor
    y: torch.Tensor
    n: int
    idx1: torch.Tensor       # [2, M1] (receiver, sender)
    feat1: torch.Tensor      # [M1] flow index for each one-hop message
    logw1: torch.Tensor
    idx2: torch.Tensor       # [2, M2] (receiver, two-hop sender)
    feat2: torch.Tensor      # [M2, F] features of the connecting flows
    logw2: torch.Tensor

    def to(self, device):
        return Graph(**{f.name: (v.to(device) if torch.is_tensor(v := getattr(self, f.name)) else v)
                        for f in fields(self)})

def _normalise(receiver, raw, n):
    """Max-scale, then sum-to-one per receiver (uniform if all raw weights are zero)."""
    mx = np.zeros(n); np.maximum.at(mx, receiver, raw)
    w = np.where(mx[receiver] > 0, raw / np.maximum(mx[receiver], 1e-12), 1.0)
    total = np.bincount(receiver, weights=w, minlength=n)
    return w / total[receiver]

def build_graph(df, x, y, cfg, mode="ajw", max_two_hop=C["graph"]["max_two_hop"], hub_cap=C["graph"]["hub_cap"], seed=42, acw=None):
    """mode: ajw (ACW + ISW) | onehop (ACW only) | uniform (equal weights, both hops) |
    noacw (equal one-hop weights) | noisw (equal two-hop weights). acw names a definition in acw.py."""
    if mode in ("ajw", "onehop", "noisw") and acw not in ACW:
        raise ValueError(f"choose acw from {list(ACW)}")
    rng = np.random.default_rng(seed)
    E = len(df)
    codes, uniques = pd.factorize(pd.concat([df[cfg["src"]], df[cfg["dst"]]], ignore_index=True))
    n, src, dst = len(uniques), codes[:E], codes[E:]
    recv, send = np.concatenate([src, dst]), np.concatenate([dst, src])   # bidirectional messages
    flow = np.concatenate([np.arange(E), np.arange(E)])

    # unique neighbour pairs and the mean feature vector of each pair's parallel flows
    key = recv.astype(np.int64) * n + send
    pkey, inv, mult = np.unique(key, return_inverse=True, return_counts=True)
    pu, pv = pkey // n, pkey % n
    pfeat = np.zeros((len(pkey), x.shape[1]), np.float32)
    np.add.at(pfeat, inv, x[flow])
    pfeat /= mult[:, None]
    start = np.searchsorted(pu, np.arange(n + 1))
    nbrs = [pv[start[u]:start[u + 1]] for u in range(n)]
    cap = lambda a: a if len(a) <= hub_cap else rng.choice(a, hub_cap, replace=False)

    common = np.zeros(len(pkey))                     # |N1(u) ∩ N1(v)| per pair
    r2, s2, c2, f2 = [], [], [], []
    for u in range(n):
        mine = nbrs[u]
        if len(mine) == 0:
            continue
        via = cap(mine)                              # hubs are subsampled to bound cost
        lists = [cap(nbrs[v]) for v in via]
        reach = np.concatenate(lists)
        mids = np.repeat(via, [len(l) for l in lists])
        nodes, counts = np.unique(reach, return_counts=True)
        pos = np.minimum(np.searchsorted(nodes, mine), len(nodes) - 1)
        common[start[u]:start[u + 1]] = np.where(nodes[pos] == mine, counts[pos], 0)

        two = (nodes != u) & ~np.isin(nodes, mine)
        cand, cnt = nodes[two], counts[two]
        if len(cand) > max_two_hop:
            pick = rng.choice(len(cand), max_two_hop, replace=False)
            cand, cnt = cand[pick], cnt[pick]
        for r, c in zip(cand, cnt):
            m = mids[reach == r]
            rows = np.searchsorted(pkey, r * n + m)  # flows between r and each intermediate
            r2.append(u); s2.append(r); c2.append(c); f2.append(pfeat[rows].mean(0))

    w1 = _normalise(pu, np.ones(len(pkey)) if mode in ("uniform", "noacw") else ACW[acw](common, np.array([len(a) for a in nbrs])[pv]), n)
    with np.errstate(divide="ignore"):              # Eq. 4 can give weight 0 (log = -inf)
        logw1 = np.log(w1[inv]) - np.log(mult[inv])      # share a neighbour's weight across its flows

    if mode == "onehop" or not r2:
        r2, s2, c2, f2 = np.empty(0, int), np.empty(0, int), np.empty(0), np.empty((0, x.shape[1]))
    r2, s2, c2 = np.asarray(r2, np.int64), np.asarray(s2, np.int64), np.asarray(c2, float)
    w2 = _normalise(r2, np.ones_like(c2) if mode in ("uniform", "noisw") else c2, n)

    t = lambda a, d: torch.tensor(np.asarray(a), dtype=d)
    return Graph(x=t(x, torch.float32), src=t(src, torch.long), dst=t(dst, torch.long),
                 y=t(y, torch.long), n=n,
                 idx1=t(np.stack([recv, send]), torch.long), feat1=t(flow, torch.long),
                 logw1=t(logw1, torch.float32),
                 idx2=t(np.stack([r2, s2]), torch.long),
                 feat2=t(np.asarray(f2, np.float32).reshape(-1, x.shape[1]), torch.float32),
                 logw2=t(np.log(w2), torch.float32))
