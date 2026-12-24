"""SIMULATED NetFlow-like data for checking that the pipeline runs."""
import numpy as np, pandas as pd
r = np.random.default_rng(0)
n = 3000
y = r.choice(3, n, p=[0.6, 0.25, 0.15])
pd.DataFrame(dict(
    IPV4_SRC_ADDR=[f"10.0.{c}.{i}" for c, i in zip(y, r.integers(0, 25, n))],
    IPV4_DST_ADDR=[f"192.168.0.{i}" for i in r.integers(0, 60, n)],
    L4_SRC_PORT=r.integers(1024, 65535, n), L4_DST_PORT=r.integers(1, 1024, n),
    PROTOCOL=r.choice([6, 17], n), IN_BYTES=r.lognormal(5 + 0.4 * y, 1, n),
    OUT_BYTES=r.lognormal(5, 1, n), Label=(y > 0).astype(int),
    Attack=np.array(["Benign", "DoS", "Scan"])[y])).to_csv("system.csv", index=False)
