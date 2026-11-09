#!/usr/bin/env python3
"""box1 gate for Tyler's f24n (pre-registered 13:17): SIG in {0.15, 0.25, 0.35} (+ SIG 0 = harness reproduction of fm_f24).
VAL: SWAP for f24 in P5 = P5 - 0.07 z(fm_f24) + g z(f24n_SIG), g refit per house train half (grid 0..0.14), select {0,1} / confirm {2,3},
confirm-stitched boot P (300); also vs the SIG-0 column (like-for-like). D6: like-for-like SWAP SIG 0 -> SIG on A = probit(box5_d6_base)
+ g_f col + R102 + W6b (g's refit per half), primary = d6 events NOT in the C4 pool (Marsellus 11:31), full d6 = record.
PASS (Tyler): val confirm >= +0.00002 with P >= 0.85 AND d6 primary 4-half mean >= +0.00002."""
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as A
L = lambda p: np.load(p).astype(float).ravel(); zs = lambda x: (x - x.mean()) / x.std(); pr = lambda v: ndtri(rankdata(v) / (len(v) + 1))
D = "box/work/r167"; import os; SIGS = os.environ.get("SIGS", "0.15,0.25,0.35").split(",")
yv = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); P5 = L("box/work/combo13/box2_PROBE_P5_va.npy"); fm = zs(L("box/work/combo13/fm_f24_va.npy"))
def halves(n):
    r = np.random.default_rng(0); E = n // 10; h = [np.repeat(r.random(E) < 0.5, 10) for _ in range(2)]; return [h[0], ~h[0], h[1], ~h[1]]
def bootP(y, st, b):
    E = len(y) // 10; r = np.random.default_rng(1)
    def wauc(sc, w):
        o = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o], return_inverse=True)
        wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
        return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
    return float(np.mean([(lambda w: wauc(st, w) - wauc(b, w))(np.repeat(np.bincount(r.integers(0, E, E), minlength=E).astype(float), 10)) > 0 for _ in range(300)]))
GS = np.round(np.arange(0.0, 0.1401, 0.005), 3); SV = halves(len(yv)); base = P5 - 0.07 * fm
c0 = zs(L(f"{D}/f24n_sig0_va.npy")); print(f"repro: corr(SIG0, fm_f24) {np.corrcoef(c0, fm)[0, 1]:.5f}", flush=True)
def val_swap(nm, new, ref):
    d = []; st = P5.copy(); stb = P5.copy()
    for k, tr in enumerate(SV):
        gn = max(GS, key=lambda g: A(yv[tr], base[tr] + g * new[tr])); go = max(GS, key=lambda g: A(yv[tr], base[tr] + g * ref[tr]))
        a_, b_ = base + gn * new, base + go * ref; d.append(A(yv[~tr], a_[~tr]) - A(yv[~tr], b_[~tr]))
        if k >= 2: st[~tr] = a_[~tr]; stb[~tr] = b_[~tr]
    return d, bootP(yv, st, stb)
res = {}
for s in SIGS:
    c = zs(L(f"{D}/f24n_sig{s}_va.npy"))
    d1, p1 = val_swap(s, c, fm); d2, p2 = val_swap(s, c, c0); res[s] = (d1, p1, d2, p2)
    print(f"VAL SIG {s}: vs fm_f24 d {np.round(np.array(d1) * 1e6).astype(int).tolist()}e-6 conf {np.mean(d1[2:]):+.7f} P {p1:.3f} | vs SIG0 d {np.round(np.array(d2) * 1e6).astype(int).tolist()}e-6 conf {np.mean(d2[2:]):+.7f} P {p2:.3f}", flush=True)
T = np.load("data/train.npz"); d6 = np.load("box/work/combo13/box5_d6_rows.npy").astype(np.int64); yd = L("box/work/combo13/box5_d6_y.npy").astype(int)
keep = ~np.isin(T["r_ev"][d6], np.unique(T["r_ev"][np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]]))
B0 = pr(L("box/work/combo13/box5_d6_base_va.npy")); X = [zs(L("box/work/bu08/magpie_d6_r102.npy")), zs(L("box/work/bu08/wolf_w6b_d6.npy"))]
GG = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27, 0.33]; SD = halves(len(yd))
def fitA(f, tr):
    g = [0.18, 0.0, 0.15]; cols = [f] + X
    for _ in range(2):
        for j in range(3): g[j] = max(GG, key=lambda v: A(yd[tr], (B0 + sum((v if i == j else g[i]) * cols[i] for i in range(3)))[tr]))
    return B0 + sum(g[i] * cols[i] for i in range(3))
d60 = zs(L(f"{D}/f24n_sig0_d6.npy"))
for s in SIGS:
    c = zs(L(f"{D}/f24n_sig{s}_d6.npy")); out = {}
    for tag, msk in (("primary", keep), ("full", np.ones(len(yd), bool))):
        d = []
        for tr in SD:
            trm = tr & msk; te = ~tr & msk; a_, b_ = fitA(c, trm), fitA(d60, trm); d.append(A(yd[te], a_[te]) - A(yd[te], b_[te]))
        out[tag] = d
    v = res[s]; ok = np.mean(v[0][2:]) >= 2e-5 and v[1] >= 0.85 and np.mean(out["primary"]) >= 2e-5
    print(f"D6 SIG {s} (vs SIG0): primary {np.round(np.array(out['primary']) * 1e6).astype(int).tolist()}e-6 mean {np.mean(out['primary']):+.7f} | full mean {np.mean(out['full']):+.7f} -> {'PASS' if ok else 'fail'}", flush=True)
