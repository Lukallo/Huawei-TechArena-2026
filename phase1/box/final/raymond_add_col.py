#!/usr/bin/env python3
"""Add a standardised offset column to an existing submission CSV at the CSV (probit-rank) scale.
out = rank-uniform( probit_rank(CSV) + KAPPA * g * z_ev ),  z_ev = (clip(ev, lo, hi) - mean) / sd with lo/hi = 0.1/99.9 pct of the VAL column,
mean/sd of the clipped VAL column (build_ratkoV95 convention). KAPPA = 0.79 CSV-probit units per internal unit (measured: regression of
probit_rank(P11c) - probit_rank(P5) on the four component ev columns gives beta/g = 0.78-0.80, R2 0.997).
Usage: python3 raymond_add_col.py BASE.csv COL_va.npy COL_ev.npy g out.csv   (COL_ev must be in the CSV / pool row order)
"""
import sys, hashlib, numpy as np, pandas as pd
from scipy.stats import norm, rankdata, spearmanr
base, fva, fev, g, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]; KAPPA = 0.79
df = pd.read_csv(base); p0 = df['predicted_probability'].values.astype(float); n = len(p0); assert n == 529390
va = np.load(fva).astype(float).ravel(); ev = np.load(fev).astype(float).ravel(); assert len(ev) == n
lo, hi = np.percentile(va, [0.1, 99.9]); v = np.clip(va, lo, hi); z = (np.clip(ev, lo, hi) - v.mean()) / v.std()
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
s = pr(p0) + KAPPA * g * z; r = rankdata(s, method='ordinal'); p = r / (n + 1.0); txt = np.char.mod('%.7f', p); assert len(set(txt.tolist())) == n
pd.DataFrame({'rowid': df['rowid'].values, 'predicted_probability': txt}).to_csv(out, index=False)
print(f'wrote {out} md5 {hashlib.md5(open(out, "rb").read()).hexdigest()} spearman vs base {spearmanr(p, p0).correlation:.6f}')
