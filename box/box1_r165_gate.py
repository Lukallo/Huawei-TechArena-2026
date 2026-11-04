#!/usr/bin/env python3
"""box1 R165 gate: a new 11-way softmax model X entered in r95's SPLIT form on P5 (val, house halves rng(0), select {0,1} / confirm {2,3}):
  z = std probit-rank(X) over the side's rows, m = event mean, w = z - m
  ADD : P5 + g1 m + g2 w          (g1, g2 refit per train half, 2-pass coordinate ascent; g1 in [-0.1, 0.3], g2 in [-0.1, 0.2])
  SWAP: P5 - (0.147 m95 + 0.059 w95) + (0.147 m' + 0.059 w'), z' = std(z95 + zX) (r95 bagged with X), then g's refit as ADD on top = 0
Prints 4-half deltas and confirm-stitched boot P.   X=<path> [XR=<rows path>] python box/box1_r165_gate.py
"""
import os, numpy as np, pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
W = "box/work/combo13"; L = lambda p: np.load(p).astype(float).ravel(); zs = lambda x: (x - x.mean()) / x.std()
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]; E = len(y) // 10
def topool(v, rows):
    if rows is None: return v
    R = np.load(rows); pos = pd.Series(np.arange(len(R)), index=R).reindex(vri).values
    out = np.where(np.isnan(pos), np.nan, v[np.nan_to_num(pos, nan=0).astype(int)]); return np.where(np.isnan(out), np.nanmedian(out), out)
def split(v):
    z = zs(ndtri(rankdata(v) / (len(v) + 1))); m = np.repeat(z.reshape(-1, 10).mean(1), 10); return z, m, z - m
P5 = L(f"{W}/box2_PROBE_P5_va.npy")
z95, m95, w95 = split(topool(L(f"{W}/box5_r95clogit_va.npy"), f"{W}/box5_r95clogit_Rva.npy"))
X = topool(L(os.environ["X"]), os.environ.get("XR")); zx, mx, wx = split(X)
print(f"X AUC {A(y, X):.5f} | corr(zX, z95) {np.corrcoef(zx, z95)[0, 1]:.4f}, event-mean corr {np.corrcoef(mx[::10], m95[::10])[0, 1]:.4f}, within corr {np.corrcoef(wx, w95)[0, 1]:.4f}", flush=True)
rng = np.random.default_rng(0); H = [np.repeat(rng.random(E) < 0.5, 10) for _ in range(2)]
g_ = np.random.default_rng(1); Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
def wauc(sc, w):
    o = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o], return_inverse=True)
    wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
G1 = np.round(np.arange(-0.1, 0.3001, 0.01), 3); G2 = np.round(np.arange(-0.1, 0.2001, 0.01), 3)
def fit2(b, a1, a2, tr):
    g1 = g2 = 0.0
    for _ in range(2):
        g1 = max(G1, key=lambda g: A(y[tr], b[tr] + g * a1[tr] + g2 * a2[tr])); g2 = max(G2, key=lambda g: A(y[tr], b[tr] + g1 * a1[tr] + g * a2[tr]))
    return g1, g2
def gate(nm, b, a1, a2):
    out = []; st = b.copy()
    for rp in range(2):
        for s in (0, 1):
            tr = H[rp] if s == 0 else ~H[rp]; te = ~tr; g1, g2 = fit2(b, a1, a2, tr); sc = b + g1 * a1 + g2 * a2
            out.append((g1, g2, A(y[te], sc[te]) - A(y[te], b[te])))
            if rp == 1: st[te] = sc[te]
    ds = np.array([wauc(st, w) - wauc(b, w) for w in Wb])
    d = [o[2] for o in out]
    print(f"{nm:22s} g {[(o[0], o[1]) for o in out]} d {np.round(np.array(d) * 1e6).astype(int).tolist()}e-6 sel {np.mean(d[:2]):+.6f} conf {np.mean(d[2:]):+.6f} ({sum(x > 0 for x in d)}/4) confP {(ds > 0).mean():.3f} p10 {np.percentile(ds, 10):+.6f}", flush=True)
gate("ADD split on P5", P5, mx, wx)
zb = zs(z95 + zx); mb = np.repeat(zb.reshape(-1, 10).mean(1), 10); wb = zb - mb
P5s = P5 - (0.147 * m95 + 0.059 * w95) + (0.147 * mb + 0.059 * wb)
for side in (0, 1):
    pass
d = []
for rp in range(2):
    for s in (0, 1):
        tr = H[rp] if s == 0 else ~H[rp]; d.append(A(y[~tr], P5s[~tr]) - A(y[~tr], P5[~tr]))
ds = np.array([wauc(P5s, w) - wauc(P5, w) for w in Wb])
print(f"{'SWAP r95 -> bag(r95,X)':22s} fixed g (0.147, 0.059) d {np.round(np.array(d) * 1e6).astype(int).tolist()}e-6 mean {np.mean(d):+.6f} ({sum(x > 0 for x in d)}/4) bootP {(ds > 0).mean():.3f}", flush=True)
gate("ADD split on SWAP base", P5s, mx, wx)
