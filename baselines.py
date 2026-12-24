"""Edge-classification baselines. AJWResGAT."""
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from config import C
from model import WeightedEdgeGAT

def mean_weights(g):
    """log(1/degree) per message, so structural weighting is uniform."""
    recv = g.idx1[0]
    return -torch.bincount(recv, minlength=g.n).float()[recv].log()

class SageLayer(nn.Module):
    def __init__(self, hidden, feat_dim):
        super().__init__()
        self.lin = nn.Linear(2 * hidden + feat_dim, hidden)

    def forward(self, h, g, x):
        recv, send = g.idx1
        msg = torch.cat([h[send], x[g.feat1]], -1)
        agg = h.new_zeros(g.n, msg.size(1)).index_add(0, recv, msg)
        agg = agg / torch.bincount(recv, minlength=g.n).clamp_min(1)[:, None]
        return F.relu(self.lin(torch.cat([h, agg], -1)))

class EGraphSAGE(nn.Module):
    """Two mean-aggregation layers over edge features; edge = [h_u, h_v].
    residual=True (E-GraphSAGE-M) also gives the classifier the flow's own features
    (ASSUMPTION about what 'M' means)."""
    def __init__(self, feat_dim, k, hidden=128, drop=0.2, residual=False):
        super().__init__()
        self.hidden, self.residual = hidden, residual
        self.l1, self.l2 = SageLayer(hidden, feat_dim), SageLayer(hidden, feat_dim)
        self.drop = nn.Dropout(drop)
        self.cls = nn.Linear(2 * hidden + (feat_dim if residual else 0), k)

    def encode(self, g):
        x = self.drop(g.x)
        h = g.x.new_ones(g.n, self.hidden)
        return self.l2(self.drop(self.l1(h, g, x)), g, x)

    def classify(self, g, h, edges):
        parts = [h[g.src[edges]], h[g.dst[edges]]] + ([g.x[edges]] if self.residual else [])
        return self.cls(self.drop(torch.cat(parts, -1)))

class AttentionBaseline(nn.Module):
    """edge_messages=False: plain GAT, node input = mean of incident flow features (ASSUMPTION).
    edge_messages=True: E-ResGAT style, attention over edge features with residuals."""
    def __init__(self, feat_dim, k, hidden=128, drop=0.2, heads=4, edge_messages=False):
        super().__init__()
        self.edge = edge_messages
        d = feat_dim if edge_messages else 0
        self.init = nn.Linear(feat_dim, hidden)
        self.l1 = WeightedEdgeGAT(hidden, d, heads, drop)
        self.l2 = WeightedEdgeGAT(hidden, d, heads, drop)
        self.drop = nn.Dropout(drop)
        self.cls = nn.Linear(2 * hidden + feat_dim, k)

    def encode(self, g):
        x = self.drop(g.x)
        recv = g.idx1[0]
        if self.edge:
            h, feat = self.init(g.x.new_ones(g.n, g.x.size(1))), x[g.feat1]
        else:
            total = x.new_zeros(g.n, x.size(1)).index_add(0, recv, x[g.feat1])
            h = self.init(total / torch.bincount(recv, minlength=g.n).clamp_min(1)[:, None])
            feat = x.new_zeros(len(recv), 0)
        w = mean_weights(g)
        h1 = self.l1(h, g.idx1, feat, w)
        h2 = self.l2(h1, g.idx1, feat, w)
        return h1 + h2 if self.edge else h2

    def classify(self, g, h, edges):
        return self.cls(self.drop(torch.cat([h[g.src[edges]], h[g.dst[edges]], g.x[edges]], -1)))

def line_graph(src, dst, per_end=C["graph"]["line_neighbors"], seed=0):
    """(receiver flow, sender flow) pairs for flows that share a host.
    Up to per_end flows are sampled at each end of a flow, so hubs do not explode the graph."""
    s, d = src.cpu().numpy(), dst.cpu().numpy()
    E = len(s)
    host, flow = np.concatenate([s, d]), np.tile(np.arange(E), 2)
    order = np.argsort(host, kind="stable")
    count = np.bincount(host)
    start = np.cumsum(count) - count
    rng = np.random.default_rng(seed)
    pick = start[host][:, None] + (rng.random((2 * E, per_end)) * count[host][:, None]).astype(np.int64)
    pairs = np.stack([np.repeat(flow, per_end), flow[order][pick].ravel()], 1)
    pairs = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0)
    return torch.tensor(pairs.T, dtype=torch.long, device=src.device)

class ELineGAT(nn.Module):
    """Attention over the line graph: flows are nodes, adjacent if they share a host."""
    def __init__(self, feat_dim, k, hidden=128, drop=0.2, heads=4):
        super().__init__()
        self.init = nn.Linear(feat_dim, hidden)
        self.l1 = WeightedEdgeGAT(hidden, 0, heads, drop)
        self.l2 = WeightedEdgeGAT(hidden, 0, heads, drop)
        self.drop = nn.Dropout(drop)
        self.cls = nn.Linear(hidden, k)
        self._cache = (None, None)

    def encode(self, g):
        if self._cache[0] is not g:
            self._cache = (g, line_graph(g.src, g.dst))
        idx = self._cache[1]
        h = self.init(self.drop(g.x))
        feat, w = h.new_zeros(idx.size(1), 0), h.new_zeros(idx.size(1))
        return self.l2(self.l1(h, idx, feat, w), idx, feat, w)

    def classify(self, g, h, edges):
        return self.cls(self.drop(h[edges]))

def make_baseline(name, feat_dim, k, hidden, drop):
    if name == "elinegat":
        return ELineGAT(feat_dim, k, hidden, drop)
    if name.startswith("egraphsage"):
        return EGraphSAGE(feat_dim, k, hidden, drop, residual=name.endswith("_m"))
    return AttentionBaseline(feat_dim, k, hidden, drop, edge_messages=name == "eresgat")
