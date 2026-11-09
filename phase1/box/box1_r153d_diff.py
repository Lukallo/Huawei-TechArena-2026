#!/usr/bin/env python3
"""box1 R153d: does the old-vs-recent taste difference carry beyond gA5's product form? Base = B176 + 0.0175 * R153 anti10 ADD (fixed).
Columns (all < C4, R25 c4 V, Rocchio U vs anti-decay Rocchio U_a tau 30 d), staircase-residualised as in GRID A (W on within parts of the
P5 offsets, E on event means) and also on anti10:  dW = cos(U_a,v) - cos(U,v) [W]; dW_x_lev, dW_x_lclk [W]; dmax = max_j cos(U_a,v_j) -
max_j cos(U,v_j) [E]; amax = max_j cos(U_a, v_j) [E]; joint-b14 analogues are N/A (no anti fit). g per train half, 4 house halves + conf boot.
"""
import sys, numpy as np
sys.path.insert(0, "box"); sys.argv = ["x"]
import box1_gridA as GA
from sklearn.metrics import roc_auc_score as A
C4 = GA.C4; unit = GA.unit; zs = GA.zs; u, i = GA.u, GA.i
V = unit(np.load("box/work/r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64))
def roc(w):
    S = np.zeros((GA.NU, 8)); np.add.at(S, GA.cu, V[GA.ci] * w[:, None]); return unit(S)
c0 = (roc(np.ones(len(GA.cu)))[u] * V[i]).sum(1); ca = (roc(np.exp(np.minimum((C4 - GA.ct) / (30 * 86400.0), 30)))[u] * V[i]).sum(1)
mx = lambda v: np.repeat(v.reshape(-1, 10).max(1), 10)
GA.Fz["dW"] = zs(ca - c0); GA.Fz["one"] = np.ones(len(u)); GA.Fz["dmax"] = zs(mx(ca) - mx(c0)); GA.Fz["amax"] = zs(mx(ca))
X10 = np.load("box/work/gridA/up153/box1_r153anti10_add_va.npy").astype(float)
B = np.load("box/work/combo13/box3_B176_va.npy").ravel().astype(float) + 0.0175 * X10; y = GA.y; H = GA.halves; E = GA.E
def res(c): return zs(c - np.dot(c, X10) / np.dot(X10, X10) * X10)
cols = {"dW": res(GA.column("dW", "one", "W")), "dW_x_lev": res(GA.column("dW", "u_lev", "W")), "dW_x_lclk": res(GA.column("dW", "i_lclk", "W")),
        "dW_x_hc": res(GA.column("dW", "u_hc", "E")), "dmax": res(GA.column("dmax", "one", "E")), "amax": res(GA.column("amax", "one", "E"))}
G = np.round(np.arange(-0.03, 0.0301, 0.0025), 4)
g_ = np.random.default_rng(1); Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
for n, c in cols.items():
    out = []
    for rp in range(2):
        for s in (0, 1):
            tr = H[rp] if s == 0 else ~H[rp]; g = max(G, key=lambda gg: A(y[tr], B[tr] + gg * c[tr])); out.append((g, A(y[~tr], B[~tr] + g * c[~tr]) - A(y[~tr], B[~tr])))
    st = B.copy(); st[~H[1]] = (B + out[2][0] * c)[~H[1]]; st[H[1]] = (B + out[3][0] * c)[H[1]]
    ds = np.array([wauc(st, w) - wauc(B, w) for w in Wb])
    print(f"{n:10s} g {[float(o[0]) for o in out]} d {np.round([o[1] * 1e5 for o in out], 1)}e-5 con {np.mean([o[1] for o in out[2:]]):+.6f} P {(ds > 0).mean():.3f}", flush=True)
    np.save(f"box/work/gridA/r153d_{n}_va.npy", c.astype(np.float32))
