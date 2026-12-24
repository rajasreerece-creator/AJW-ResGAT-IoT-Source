"""python -m unittest tests -v   (uses small hand-made or random inputs, no real data)"""
import unittest
import numpy as np, pandas as pd, torch
from baselines import line_graph, make_baseline
from bootstrap import paired_bootstrap
from graph import build_graph
from model import AJWResGAT
from splits import disjoint_split

CFG = dict(src="s", dst="d")

def toy(edges, k=2, **kw):
    df = pd.DataFrame(edges, columns=["s", "d"])
    x = np.random.default_rng(0).normal(size=(len(df), 5)).astype(np.float32)
    return df, build_graph(df, x, np.arange(len(df)) % k, CFG, **kw)

class Tests(unittest.TestCase):
    def test_eq6e_hand_example(self):
        # u-a, u-b, u-d, a-b: shared neighbours 1, 1, 0 -> weights .4, .4, .2
        df, g = toy([("u", "a"), ("u", "b"), ("u", "d"), ("a", "b")], mode="ajw", acw="eq6e")
        recv, send = g.idx1
        u = int(g.src[0])
        w = {int(s): float(v) for r, s, v in zip(recv, send, g.logw1.exp()) if int(r) == u}
        got = [w[int(g.dst[i])] for i in (0, 1, 2)]
        np.testing.assert_allclose(got, [0.4, 0.4, 0.2], rtol=1e-6)

    def test_acw_must_be_chosen(self):
        with self.assertRaises(ValueError):
            toy([("a", "b")], mode="ajw")

    def test_manuscript_figure2_eq4(self):
        """Edges as listed in Eq. 3. Printed contributions for F, I, C (3, 4, 3) are NOT reproduced."""
        hop = "BHGDFICE"
        lists = dict(B="TH", H="HS", G="Q", D="MQ", F="PM", I="NKO", C="JO", E="JOTR")
        edges = [("A", s) for s in hop] + [(s, t) for s, ts in lists.items() for t in ts if s != t]
        expected = dict(eq4_exclude=[2, 2, 1, 2, 2, 3, 2, 4], eq4_include=[3, 3, 2, 3, 3, 4, 3, 5])
        for acw, counts in expected.items():
            df, g = toy(edges, mode="ajw", acw=acw)
            a = int(g.src[0])
            w = {int(s): float(v) for r, s, v in zip(*g.idx1, g.logw1.exp()) if int(r) == a}
            got = [w[int(g.dst[i])] for i in range(8)]
            np.testing.assert_allclose(got, np.array(counts) / sum(counts), rtol=1e-5)

    def test_zero_weights_keep_gradients_finite(self):
        _, g = toy([("a", "b"), ("a", "c"), ("b", "c"), ("a", "d")], mode="ajw", acw="eq4_exclude")
        m = AJWResGAT(5, 2, hidden=64)
        torch.nn.functional.cross_entropy(m.classify(g, m.encode(g), torch.arange(4)), g.y).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None))

    def test_line_graph_uses_shared_hosts(self):
        # flows 0 (a-b) and 1 (b-c) share host b; flow 2 (d-e) is isolated
        _, g = toy([("a", "b"), ("b", "c"), ("d", "e")], mode="noacw")
        pairs = set(map(tuple, line_graph(g.src, g.dst).T.tolist()))
        self.assertEqual(pairs, {(0, 1), (1, 0)})
        m = make_baseline("elinegat", 5, 2, 64, 0.0).eval()
        before = m.encode(g).detach().clone()
        g.x[1] += 1
        after = m.encode(g)
        self.assertFalse(torch.allclose(before[0], after[0]))
        self.assertTrue(torch.allclose(before[2], after[2]))

    def test_disjoint_split_shares_no_host(self):
        r = np.random.default_rng(1)
        df = pd.DataFrame(dict(s=r.integers(0, 50, 2000), d=r.integers(0, 50, 2000)))
        hosts = [set(p.s) | set(p.d) for p in disjoint_split(df, CFG, 42, [0.7, 0.15, 0.15])]
        self.assertFalse(hosts[0] & hosts[1] or hosts[0] & hosts[2] or hosts[1] & hosts[2])

    def test_every_model_binary_and_multiclass(self):
        edges = [("a", "b"), ("b", "c"), ("c", "d"), ("d", "a"), ("a", "c"), ("e", "a")]
        for k in (2, 3, 10):
            _, g = toy(edges, k, mode="ajw", acw="eq6e")
            models = [AJWResGAT(5, k, hidden=64)] + [
                make_baseline(n, 5, k, 64, 0.1) for n in ("gat", "egraphsage", "egraphsage_m", "eresgat", "elinegat")]
            for m in models:
                out = m.classify(g, m.encode(g), torch.arange(len(edges)))
                self.assertEqual(out.shape, (len(edges), k))
                torch.nn.functional.cross_entropy(out, g.y).backward()

    def test_bootstrap_identical_predictions(self):
        y = np.array([0, 0, 1, 1, 2, 2])
        p = np.array([0, 1, 1, 1, 2, 0])
        self.assertEqual(paired_bootstrap(y, p, p, 3, reps=200)["macro_f1_difference_ci"], [0.0, 0.0])
