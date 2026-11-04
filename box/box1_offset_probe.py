#!/usr/bin/env python3
"""box1 quick offset probe (house halves, honest): base = probit(rank(combo val side)); cand = base + g * probit-rank(F) (F demeaned within
event optionally: DEMEAN=1 removes the event mean, so only the within-event part moves; DEMEAN=2 keeps only the event mean);
g picked on the train half (grid), test-half deltas over 2 reps x 2 halves, + stitched bootstrap. Probe only (box2's harness is canonical).
  python box/box1_offset_probe.py <combo_va.npy> <F_va.npy> [F_Rva.npy]
"""
import os, sys
import numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; n = len(y); E = n // 10
b = ndtri(rankdata(np.load(sys.argv[1]).ravel()) / (n + 1))
f = np.load(sys.argv[2]).ravel().astype(float)
if len(sys.argv) > 3:
    r = np.load(sys.argv[3]); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values; f = f[pos.astype(int)]
fz = ndtri(rankdata(f) / (n + 1)); M = int(os.environ.get("DEMEAN", 0))
em = np.repeat(fz.reshape(-1, 10).mean(1), 10)
fz = fz - em if M == 1 else (em if M == 2 else fz)
G = [float(x) for x in os.environ.get("GRID", "-0.1,-0.05,-0.02,0.0,0.02,0.05,0.07,0.1,0.15,0.2,0.3").split(",")]
rng = np.random.default_rng(0); dts = []; gs = []; out = np.zeros(n)
for rep in range(2):
    half = np.repeat(rng.random(E) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr; a = [roc_auc_score(y[tr], b[tr] + g * fz[tr]) for g in G]; g = G[int(np.argmax(a))]
        dt = roc_auc_score(y[te], b[te] + g * fz[te]) - roc_auc_score(y[te], b[te]); dts.append(dt); gs.append(g)
        if rep == 0: out[te] = (b + g * fz)[te]
dts = np.array(dts)
def wauc(s, w):
    o = np.argsort(s, kind="mergesort"); u, inv = np.unique(s[o], return_inverse=True)
    wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
g_ = np.random.default_rng(1); ds = np.array([wauc(out, w) - wauc(b, w) for w in (np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300))])
print(f"{os.path.basename(sys.argv[2])} DEMEAN={M}: g {gs} | test deltas {np.round(dts, 6).tolist()} mean {dts.mean():+.6f} ({int((dts > 0).sum())}/4) | bootstrap P>0 {(ds > 0).mean():.3f}, 10th pct {np.percentile(ds, 10):+.6f}")
