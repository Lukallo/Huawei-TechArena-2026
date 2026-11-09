#!/usr/bin/env python3
"""R152 FIXED-g check (box5, vincent 04:15 'ratkoV95-ns'): on a day-6 base, A = REF + g·(f24, R102, W6b) with g refit per house train half
(coordinate ascent, grid -0.05..0.4); B = A's fit + FIXED val g's on the rest, each column z-scored on its own (d6) side and clipped at its
own 0.1 / 99.9 percentiles (vincent's build transform). Per-half test delta B - A, stitched out-of-sample bootstrap (each event scored with the
fit of the confirm half where it was test). FIXED='name:file:g,...'.
  BASEF=<d6 base> FIXED='gA5:f:0.01875,...' python box/box5_r152_fixedg.py
"""
import os

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

D = "box/work/box5_r152/"; M = "../box5_dl/d6/"
base = np.load(os.environ.get("BASEF", D + "box5_d6_base_va.npy")).astype(np.float64); y = np.load(D + "box5_d6_y.npy").astype(int); N = len(y); NE = N // 10
REF = norm.ppf(rankdata(base) / (N + 1))
zc = lambda f: (lambda c: np.clip(c, *np.percentile(c, [0.1, 99.9])))((lambda c: (c - c.mean()) / c.std())(np.load(f).astype(np.float64).ravel()))
A = [zc(M + "magpie_d6_f24.npy"), zc(M + "magpie_d6_r102.npy"), zc(M + "wolf_d6_w6b.npy" if os.path.exists(M + "wolf_d6_w6b.npy") else M + "wolf_w6b_d6.npy")]
FIX = []
for spec in os.environ["FIXED"].split(","):
    nm, f, g = spec.split(":"); FIX.append((nm, zc(f), float(g)))
fixed = sum(g * c for _, c, g in FIX)
G = np.round(np.arange(-0.05, 0.4001, 0.01), 3)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(NE) < 0.5, 10); splits += [h, ~h]


def fitA(tr):
    g = np.zeros(3)
    for _ in range(2):
        for j in range(3):
            rest = REF + sum(g[i] * A[i] for i in range(3) if i != j)
            g[j] = max(G, key=lambda v: AUC(y[tr], rest[tr] + v * A[j][tr]))
    return g


dd, sa, sb = [], REF.copy(), REF.copy()
for h, tr in enumerate(splits):
    te = ~tr; g = fitA(tr); a = REF + sum(g[i] * A[i] for i in range(3)); b = a + fixed
    dd.append(AUC(y[te], b[te]) - AUC(y[te], a[te]))
    if h >= 2:
        sa[te] = a[te]; sb[te] = b[te]
dd = np.array(dd); rb = np.random.default_rng(1)
bs = np.array([(lambda i: AUC(y[i], sb[i]) - AUC(y[i], sa[i]))((e[:, None] * 10 + np.arange(10)).ravel()) for e in (rb.choice(NE, NE) for _ in range(1000))])
print(f"FIXED-g B-A ({os.path.basename(os.environ.get('BASEF', 'single'))}; {[(n, g) for n, _, g in FIX]}): select [{dd[0]:+.6f} {dd[1]:+.6f}] | "
      f"confirm [{dd[2]:+.6f} {dd[3]:+.6f}] (mean {dd[2:].mean():+.6f}) | 4-half {dd.mean():+.6f} ({int((dd > 0).sum())}/4); boot P {(bs > 0).mean():.2f} "
      f"p10 {np.percentile(bs, 10):+.6f}", flush=True)
