#!/usr/bin/env python3
"""F2 assembly: transplant a rebuilt P5 (P5') into the counted chain without rebuilding the riders.
B+L22 = rank( 0.25 pr(P5) + 1.25 pr(P11c) - 0.5 pr(P10) ) + riders, and P11c / P10 are P5 + fixed pieces, so the chain is
linear in pr(P5) with total coefficient 0.25 + 1.25 - 0.5 = 1.0. Hence, to first order,
    NEW = rank( pr(BASE) + w * (pr(P5') - pr(P5)) ),   w = 1.0   (BASE = the counted file, e.g. B+L22 f6d59085 or +C2)
Exact rebuild through build_ratkoV95 is preferred for the final file; this gives the candidate and its md5 in seconds and a
cross-check (corr of the two increments should be > 0.99).
Usage: python3 raymond_transplant.py BASE.csv P5.csv P5prime.csv out.csv [w]
"""
import sys, hashlib, numpy as np, pandas as pd
from scipy.stats import norm, rankdata, spearmanr
base, p5, p5n, out = sys.argv[1:5]; w = float(sys.argv[5]) if len(sys.argv) > 5 else 1.0
B, A, N = (pd.read_csv(f) for f in (base, p5, p5n))
assert (B['rowid'].values == A['rowid'].values).all() and (A['rowid'].values == N['rowid'].values).all(), 'rowid order differs'
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
zb, za, zn = (pr(d['predicted_probability'].values.astype(float)) for d in (B, A, N))
d = zn - za; s = zb + w * d; n = len(s)
r = rankdata(s, method='ordinal'); p = r / (n + 1.0); txt = np.char.mod('%.7f', p); assert len(set(txt.tolist())) == n
pd.DataFrame({'rowid': B['rowid'].values, 'predicted_probability': txt}).to_csv(out, index=False)
W = lambda c: (c.reshape(-1, 10) - c.reshape(-1, 10).mean(1, keepdims=True)).ravel()
print(f"wrote {out} md5 {hashlib.md5(open(out, 'rb').read()).hexdigest()}; P5'-P5: sd {d.std():.4f} within {W(d).std():.4f}; "
      f"spearman new vs base {spearmanr(p, B['predicted_probability'].values).correlation:.6f}")
