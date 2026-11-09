#!/usr/bin/env python3
"""box4 R157 gate: ADD the 8-seed-average OOF rg residual member on the clean candidate (pool va order).
Rep 0 (halves rng(0) draw 0) = select, rep 1 = confirm. Member for rep r = mean over seeds of rgres_K*_s*_rep{r}_va.npy (z-scored);
for each side s of rep r: g picked on the other side (member is OOF there too), test delta on side s. Stitched confirm-half bootstrap (300).
"""
import glob
import os

import numpy as np
from sklearn.metrics import roc_auc_score

Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); n = len(y); E = n // 10
B = np.load("box/work/box4_cand_clean_va.npy").ravel().astype(float)
rng = np.random.default_rng(0); H = [np.repeat(rng.random(E) < 0.5, 10) for _ in range(2)]
zs = lambda v: (v - v.mean()) / v.std(); K = os.environ.get("K", "1.7")
G = np.round(np.arange(-0.05, 0.1501, 0.005), 4)
d, gs, st = [], [], B.copy()
for rp in range(2):
    fs = sorted(glob.glob(f"box/work/r157/rgres_K{K}_s*_rep{rp}_va.npy")); m = zs(np.mean([np.load(f).astype(float) for f in fs], 0))
    print(f"rep {rp}: {len(fs)} seeds, member AUC {roc_auc_score(y, m):.5f}, corr with candidate {np.corrcoef(m, B)[0, 1]:+.3f}", flush=True)
    for side in (True, False):
        te = H[rp] == side; tr = ~te
        g = max(G, key=lambda g: roc_auc_score(y[tr], B[tr] + g * m[tr])); gs.append(float(g))
        d.append(roc_auc_score(y[te], B[te] + g * m[te]) - roc_auc_score(y[te], B[te]))
        if rp == 1:
            st[te] = (B + g * m)[te]
d = np.array(d)
def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
r1 = np.random.default_rng(1); bt = np.array([wauc(st, w) - wauc(B, w) for w in (np.repeat(np.bincount(r1.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300))])
P = (bt > 0).mean(); ok = d[2] > 0 and d[3] > 0 and P >= 0.85
print(f"R157 rg residual ADD on clean candidate: select {np.round(d[:2] * 1e5, 1)} confirm {np.round(d[2:] * 1e5, 1)}e-5 4-half {d.mean():+.6f} "
      f"g {gs} P {P:.3f} p10 {np.percentile(bt, 10):+.6f} -> {'PASS' if ok else 'fail'}", flush=True)
