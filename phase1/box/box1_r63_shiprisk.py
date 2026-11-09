#!/usr/bin/env python3
"""box1 R63 ship-risk audit: event-level bootstrap of AUC(A) - AUC(B) on the VAL_DAY=4 pool val rows, full set and random
~30 % / ~70 % event subsets (public/private-like). Global AUC via a fast rank formula on resampled events (weights = event counts).
  python box/box1_r63_shiprisk.py A_va.npy B_va.npy [B=2000]
"""
import sys, numpy as np
from scipy.stats import rankdata
A, Bf = np.load(sys.argv[1]).ravel(), np.load(sys.argv[2]).ravel(); NB = int(sys.argv[3]) if len(sys.argv) > 3 else 2000
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); ev = np.load("data/train.npz")["r_ev"][Z["va_rowidx"]]
_, e = np.unique(ev, return_inverse=True); NE = e.max() + 1
def wauc(s, w):   # weighted AUC, w = per-row multiplicity
    r = rankdata(s); o = np.argsort(s, kind="mergesort"); s_, y_, w_ = s[o], y[o], w[o]
    # handle ties via average ranks: use the Mann-Whitney with weights on tie-grouped scores
    u, inv = np.unique(s_, return_inverse=True); wp = np.bincount(inv, w_ * y_); wn = np.bincount(inv, w_ * (1 - y_))
    cn = np.cumsum(wn) - wn; return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
g = np.random.default_rng(0); one = np.ones(len(y))
d0 = wauc(A, one) - wauc(Bf, one); print(f"full val: AUC A {wauc(A, one):.5f}  B {wauc(Bf, one):.5f}  delta {d0:+.5f}")
for frac, name in ((1.0, "full-size"), (0.3, "30% (public-like)"), (0.7, "70% (private-like)")):
    ds = []
    for b in range(NB):
        k = int(NE * frac); pick = g.integers(0, NE, k) if frac == 1.0 else g.choice(NE, k, replace=False)
        cnt = np.bincount(pick, minlength=NE).astype(float); w = cnt[e]
        if frac < 1.0:    # a subset, then bootstrap within it for sampling noise of a held-out board of that size
            sub = np.flatnonzero(cnt > 0); pk = g.choice(sub, len(sub)); cnt = np.bincount(pk, minlength=NE).astype(float); w = cnt[e]
        ds.append(wauc(A, w) - wauc(Bf, w))
        if b == 299 and NB > 300: pass
    ds = np.array(ds); print(f"{name:20s} B={NB}: mean {ds.mean():+.5f}  sd {ds.std():.5f}  P(delta>0) {(ds > 0).mean():.3f}  5-95% [{np.percentile(ds, 5):+.5f}, {np.percentile(ds, 95):+.5f}]", flush=True)
