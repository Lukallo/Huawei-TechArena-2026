#!/usr/bin/env python3
"""Probit-rank blend of two already-built submission CSVs (same rowid order).

out = rank-uniform( (1-w) * probit_rank(A) + w * probit_rank(B) ), 7 decimals, tie-free.
Default: A = box2_PROBE_P5.csv, B = box2_PROBE_P9.csv, w = 0.4  ("walk P9 40 % of the way from P5").
Usage: python3 raymond_blend.py A.csv B.csv w out.csv
"""
import sys, hashlib
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata, spearmanr

a_path, b_path, w, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
A = pd.read_csv(a_path); B = pd.read_csv(b_path)
assert list(A.columns) == ['rowid', 'predicted_probability'] == list(B.columns)
assert (A['rowid'].values == B['rowid'].values).all(), 'rowid order differs'
n = len(A); assert n == 529390 and n % 10 == 0
pa = A['predicted_probability'].values.astype(np.float64); pb = B['predicted_probability'].values.astype(np.float64)
assert np.isfinite(pa).all() and np.isfinite(pb).all()
def probit_rank(x): return norm.ppf((rankdata(x) - 0.5) / len(x))
za, zb = probit_rank(pa), probit_rank(pb)
s = (1.0 - w) * za + w * zb
r = rankdata(s, method='ordinal')            # tie-free by construction
p = r / (n + 1.0)
txt = np.char.mod('%.7f', p)
assert len(set(txt.tolist())) == n, 'ties after formatting'
pd.DataFrame({'rowid': A['rowid'].values, 'predicted_probability': txt}).to_csv(out, index=False)
md5 = hashlib.md5(open(out, 'rb').read()).hexdigest()
d = probit_rank(p) - za; db = d.reshape(-1, 10); within = db - db.mean(1, keepdims=True)
print(f'wrote {out}  md5 {md5}  rows {n}  w {w}')
print(f'spearman vs A {spearmanr(p, pa).correlation:.6f}  vs B {spearmanr(p, pb).correlation:.6f}')
print(f'perturbation vs A in probit-rank units: sd {d.std():.5f}  within-event sd {within.std():.5f}  '
      f'(B vs A: sd {(zb-za).std():.5f}); corr(D, w*(zB-zA)) {np.corrcoef(d, w*(zb-za))[0,1]:.5f}')
