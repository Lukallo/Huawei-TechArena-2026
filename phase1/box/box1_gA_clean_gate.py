#!/usr/bin/env python3
"""box1: old vs CLEAN (deduped, future-free pool) gate of gA5 / anti10 / T3 on B176 (house halves rng(0); g per train half; confirm boot).
For each component X: base_X = B176 + 0.0175 anti10_old with X's own term removed; ADD old X vs ADD new X (each std); reports 4-half deltas."""
import numpy as np
from sklearn.metrics import roc_auc_score as A
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); E = len(y) // 10
rng = np.random.default_rng(0); H = [np.repeat(rng.random(E) < 0.5, 10) for _ in range(2)]
zs = lambda x: (x - x.mean()) / x.std(); L = lambda p: np.load(p).astype(float).ravel()
B = L("box/work/combo13/box3_B176_va.npy"); D = "box/work/gAclean"
GG = {"taste_r25_x_i_lclk_W": 0.025, "taste_r25_x_u_lev_W": 0.0175, "i_lastclk_x_i_lastclk_E": -0.015, "taste_r25_x_u_hc_E": -0.015, "taste_b14_x_h_len_W": 0.005}
gold = zs(sum(g * L(f"box/work/gridA/up/box1_gA_{k}_va.npy") for k, g in GG.items())); gnew = zs(L(f"{D}/box1c_gA5comp_va.npy"))
aold = L("box/work/gridA/up153/box1_r153anti10_add_va.npy"); anew = L(f"{D}/box1c_anti10_add_va.npy")
told = zs(L("box/work/gridA2/win_T3_i_age_x_h_len_E_va.npy")); tnew = zs(L(f"{D}/box1c_gA2_T3_i_age_x_h_len_E_va.npy"))
g_ = np.random.default_rng(1); Wb = [np.repeat(np.bincount(g_.integers(0, E, E), minlength=E).astype(float), 10) for _ in range(300)]
def wauc(sc, w):
    o_ = np.argsort(sc, kind="mergesort"); _, inv = np.unique(sc[o_], return_inverse=True)
    wp = np.bincount(inv, w[o_] * y[o_]); wn = np.bincount(inv, w[o_] * (1 - y[o_])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
G = np.round(np.arange(-0.06, 0.0601, 0.0025), 4)
def gate(base, c, tag):
    out = []
    for rp in range(2):
        for s in (0, 1):
            tr = H[rp] if s == 0 else ~H[rp]; g = max(G, key=lambda gg: A(y[tr], base[tr] + gg * c[tr])); out.append((g, A(y[~tr], base[~tr] + g * c[~tr]) - A(y[~tr], base[~tr])))
    st = base.copy(); st[~H[1]] = (base + out[2][0] * c)[~H[1]]; st[H[1]] = (base + out[3][0] * c)[H[1]]
    ds = np.array([wauc(st, w) - wauc(base, w) for w in Wb])
    print(f"{tag:14s} g {[float(o[0]) for o in out]} d {np.round([o[1] * 1e5 for o in out], 1)}e-5 sel {np.mean([o[1] for o in out[:2]]):+.6f} con {np.mean([o[1] for o in out[2:]]):+.6f} P {(ds > 0).mean():.3f} p10 {np.percentile(ds, 10):+.6f}", flush=True)
print(f"corr old/new: gA5 {np.corrcoef(gold, gnew)[0,1]:.5f} anti10 {np.corrcoef(aold, anew)[0,1]:.5f} T3 {np.corrcoef(told, tnew)[0,1]:.5f}")
bg = B - 0.0275 * gold + 0.0175 * aold
gate(bg, gold, "gA5 OLD"); gate(bg - 0.0175 * aold + 0.0175 * anew, gnew, "gA5 NEW")
ba = B
gate(ba, aold, "anti10 OLD"); bn = B - 0.0275 * gold + 0.0275 * gnew; gate(bn, anew, "anti10 NEW|gA5new")
bt = B + 0.0175 * aold; gate(bt, told, "T3 OLD"); gate(B - 0.0275 * gold + 0.0275 * gnew + 0.0175 * anew, tnew, "T3 NEW|new")
gate(B - 0.0275 * gold, 0.0275 * gnew + 0.0175 * anew, "gA5+anti NEW")
gate(B - 0.0275 * gold, 0.0275 * gold + 0.0175 * aold, "gA5+anti OLD")
