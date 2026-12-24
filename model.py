"""AJW-ResGAT: two weighted residual graph attention branches and an edge classifier."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import C

class WeightedEdgeGAT(nn.Module):
    """Multi-head attention over edge-featured messages, biased by a fixed structural prior."""
    def __init__(self, hidden, feat_dim, heads, attn_drop):
        super().__init__()
        self.h, self.d = heads, hidden // heads
        self.msg = nn.Linear(hidden + feat_dim, hidden, bias=False)
        self.q = nn.Linear(hidden, hidden, bias=False)
        self.att = nn.Parameter(torch.empty(heads, 2 * self.d))
        self.res = nn.Linear(hidden + feat_dim, hidden)          # W' residual term
        self.drop = nn.Dropout(attn_drop)
        for p in (self.msg.weight, self.q.weight, self.att, self.res.weight):
            nn.init.xavier_uniform_(p)

    def forward(self, h, idx, feat, logw):
        n = h.size(0)
        out = h.new_zeros(n, self.h * self.d)
        wsum = h.new_zeros(n, feat.size(1))
        if idx.size(1):
            recv, send = idx
            m = self.msg(torch.cat([h[send], feat], -1)).view(-1, self.h, self.d)
            q = self.q(h).view(n, self.h, self.d)[recv]
            score = F.leaky_relu((torch.cat([m, q], -1) * self.att).sum(-1), 0.2)
            score = score + logw[:, None]                        # alpha is proportional to w * exp(e)
            top = score.new_full((n, self.h), -1e30).scatter_reduce(
                0, recv[:, None].expand_as(score), score, "amax")
            a = (score - top[recv]).exp()
            z = a.new_zeros(n, self.h).index_add(0, recv, a)
            a = self.drop(a / z[recv].clamp_min(1e-12))
            out = out.index_add(0, recv, (a[..., None] * m).flatten(1))
            wsum = wsum.index_add(0, recv, logw.exp()[:, None] * feat)
        return F.elu(out + self.res(torch.cat([h, wsum], -1)))

class Branch(nn.Module):
    def __init__(self, feat_dim, hidden, heads, attn_drop):
        super().__init__()
        self.l1 = WeightedEdgeGAT(hidden, feat_dim, heads, attn_drop)
        self.l2 = WeightedEdgeGAT(hidden, feat_dim, heads, attn_drop)

    def forward(self, h, idx, feat, logw):
        h1 = self.l1(h, idx, feat, logw)
        return h1 + self.l2(h1, idx, feat, logw)                 # identity residual block

class AJWResGAT(nn.Module):
    def __init__(self, feat_dim, n_classes, hidden=128, heads=C["model"]["heads"],
                 in_drop=0.2, attn_drop=0.2, feat_drop=C["model"]["feature_dropout"]):
        super().__init__()
        self.in_drop = nn.Dropout(in_drop)
        self.init = nn.Linear(feat_dim, hidden)                  # projects the all-ones node vector
        self.one = Branch(feat_dim, hidden, heads, attn_drop)
        self.two = Branch(feat_dim, hidden, heads, attn_drop)
        self.drop = nn.Dropout(feat_drop)
        self.cls = nn.Linear(4 * hidden + feat_dim, n_classes)

    def encode(self, g):
        x = self.in_drop(g.x)
        h0 = self.init(g.x.new_ones(g.n, g.x.size(1)))
        h1 = self.one(h0, g.idx1, x[g.feat1], g.logw1)
        h2 = self.two(h0, g.idx2, self.in_drop(g.feat2), g.logw2)
        if g.idx2.size(1) == 0:
            h2 = torch.zeros_like(h1)
        else:                                                    # nodes without two-hop neighbours
            has = torch.zeros(g.n, 1, device=h1.device)
            has[g.idx2[0]] = 1
            h2 = h2 * has
        return torch.cat([h1, h2], -1)

    def classify(self, g, h, edges):
        z = torch.cat([h[g.src[edges]], h[g.dst[edges]], g.x[edges]], -1)
        return self.cls(self.drop(z))
