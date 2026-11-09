#!/usr/bin/env python3
"""box4 R165 d6 leg: r95-split ADD of a new clogit model on day 6. Base = probit(box5_d6_base) + f24 / R102 / W6b (z own side, g refit per
train half by coordinate ascent; = P5's model offsets at C6 minus r95, which has no d6 file). Candidate = (m, d) from z = std probit(rank p_d6):
m = event mean, d = z − m; (g_m, g_d) picked jointly per train half on GRID; house halves rng(0) x 2 on d6 events; 4-half mean + stitched
confirm bootstrap.   P6=<model d6 npy> python box/box4_r165_d6gate.py
"""
import os
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
L = lambda p: np.load(p).astype(np.float64).ravel(); pr = lambda x: ndtri(rankdata(x) / (len(x) + 1))
def z(a): a = (a - a.mean()) / a.std(); lo, hi = np.percentile(a, [0.1, 99.9]); return np.clip(a, lo, hi)
D = "../box4_r98/d6"; y6 = L(f"{D}/box5_d6_y.npy").astype(int); n6 = len(y6) // 10
b6 = pr(L(f"{D}/box5_d6_base_va.npy")); X6 = [z(L(f"{D}/magpie_d6_f24.npy")), z(L(f"{D}/magpie_d6_r102.npy")), z(L(f"{D}/wolf_w6b_d6.npy"))]
GG = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27]; GM = [-0.1, -0.05, 0, 0.05, 0.1, 0.15, 0.2, 0.3]; GD = [-0.05, 0, 0.03, 0.06, 0.1, 0.15]
r = np.random.default_rng(0); S = []
for _ in range(2):
    h = np.repeat(r.random(n6) < 0.5, 10); S += [h, ~h]
zz = pr(L(os.environ["P6"])); zz = (zz - zz.mean()) / zz.std(); m = np.repeat(zz.reshape(-1, 10).mean(1), 10); d = zz - m
d_, gs, st, sb = [], [], np.zeros(len(y6)), np.zeros(len(y6))
for k, tr in enumerate(S):
    g = [0.18, 0.0, 0.15]
    for _ in range(2):
        for j in range(3): g[j] = max(GG, key=lambda v: A(y6[tr], (b6 + sum((v if i == j else g[i]) * X6[i] for i in range(3)))[tr]))
    B = b6 + sum(g[i] * X6[i] for i in range(3)); te = ~tr
    best = max(((a, b) for a in GM for b in GD), key=lambda ab: A(y6[tr], (B + ab[0] * m + ab[1] * d)[tr])); gs.append(best)
    s = B + best[0] * m + best[1] * d; d_.append(A(y6[te], s[te]) - A(y6[te], B[te]))
    if k >= 2: st[te] = s[te]; sb[te] = B[te]
d_ = np.array(d_)
def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y6[o_]); wn = np.bincount(inv, w[o_] * (1 - y6[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
r1 = np.random.default_rng(1); bt = np.array([wauc(st, w) - wauc(sb, w) for w in (np.repeat(np.bincount(r1.integers(0, n6, n6), minlength=n6).astype(float), 10) for _ in range(1000))])
print(f"D6 r95-split ADD {os.path.basename(os.environ['P6'])}: AUC model {A(y6, zz):.5f}; [{' '.join(f'{x * 1e6:+.0f}' for x in d_)}]e-6 sel {d_[:2].mean():+.6f} "
      f"conf {d_[2:].mean():+.6f} 4-half {d_.mean():+.6f} (g_m, g_d) {gs} confP {(bt > 0).mean():.3f} p10 {np.percentile(bt, 10):+.6f}", flush=True)
