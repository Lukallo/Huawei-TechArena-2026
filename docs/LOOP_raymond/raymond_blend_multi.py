#!/usr/bin/env python3
"""Generalised probit-rank blend: out = rank-uniform( sum_i w_i * probit_rank(file_i) ), 7 decimals, tie-free.
Usage: python3 raymond_blend_multi.py out.csv file1.csv:w1 file2.csv:w2 ...   (weights may be negative; they need not sum to 1)
Example (RAY - 0.5*(P10 - P5) = 1.1*P5 + 0.4*P9 - 0.5*P10):
  python3 raymond_blend_multi.py out.csv box2_PROBE_P5.csv:1.1 box2_PROBE_P9.csv:0.4 box2_PROBE_P10.csv:-0.5
"""
import sys, hashlib
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata, spearmanr
out = sys.argv[1]; parts = [(p.rsplit(':', 1)[0], float(p.rsplit(':', 1)[1])) for p in sys.argv[2:]]
def probit_rank(x): return norm.ppf((rankdata(x) - 0.5) / len(x))
rid = None; s = None; z0 = None
for path, w in parts:
    df = pd.read_csv(path); assert list(df.columns) == ['rowid', 'predicted_probability']
    p = df['predicted_probability'].values.astype(np.float64); assert np.isfinite(p).all()
    if rid is None: rid = df['rowid'].values; n = len(p); assert n == 529390 and n % 10 == 0; s = np.zeros(n)
    assert (df['rowid'].values == rid).all(), f'rowid order differs: {path}'
    z = probit_rank(p); s += w * z
    if z0 is None: z0 = z
r = rankdata(s, method='ordinal'); pout = r / (n + 1.0); txt = np.char.mod('%.7f', pout)
assert len(set(txt.tolist())) == n, 'ties after formatting'
pd.DataFrame({'rowid': rid, 'predicted_probability': txt}).to_csv(out, index=False)
md5 = hashlib.md5(open(out, 'rb').read()).hexdigest()
d = probit_rank(pout) - z0; db = d.reshape(-1, 10); within = db - db.mean(1, keepdims=True)
print(f'wrote {out}  md5 {md5}  rows {n}  weights {[(p.split("/")[-1], w) for p, w in parts]}')
print(f'spearman vs first file {spearmanr(pout, z0).correlation:.6f}; perturbation vs first file: sd {d.std():.5f}, within-event sd {within.std():.5f}')
