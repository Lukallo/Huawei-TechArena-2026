#!/usr/bin/env python3
"""Build P5's r95 offset on d6 (for R171) from box5_r95clogit_c6_va (6cf4c9a6, mia 11:53).
Recipe = the one that rebuilds P5's r95off_va from box5_r95clogit_va to max |d| 5.6e-17:
z = standardised probit(rank(x) / (N + 1)); r95off = 0.147 * eventmean(z) + 0.059 * (z - eventmean(z)).  Output md5 f7b82c80.
  python box/box3_r95off_d6.py
"""
import hashlib
import numpy as np
from scipy.stats import norm, rankdata
p = "box/work/r171/r95dl/box5_r95clogit_c6_va.npy"; assert hashlib.md5(open(p, "rb").read()).hexdigest()[:8] == "6cf4c9a6"
x = np.load(p).astype(np.float64).ravel(); assert len(x) == 351380 and np.isfinite(x).all()
z = norm.ppf(rankdata(x) / (len(x) + 1)); z = (z - z.mean()) / z.std(); m = np.repeat(z.reshape(-1, 10).mean(1), 10)
np.save("box/work/r170/d6off/box5_r95off_d6.npy", 0.147 * m + 0.059 * (z - m))
print(hashlib.md5(open("box/work/r170/d6off/box5_r95off_d6.npy", "rb").read()).hexdigest()[:8])
