#!/usr/bin/env python3
"""vincent PRE-REGISTERED two-period test (MESSAGES 04:2x): 5 columns on the P7 base, val + d6. No selection after the look."""
import sys; sys.path.insert(0, "box"); import numpy as np
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
L = lambda p: np.load(p).astype(float).ravel()
def z(a): a = (a - a.mean()) / a.std(); lo, hi = np.percentile(a, [0.1, 99.9]); return np.clip(a, lo, hi)
T = np.load("data/train.npz"); Z = G.Z; C = "vin/comp"
def mycdm(tag, items):
    acc = 0
    for src in ["svd8", "svd16", "svd24", "svd32", "svd48", "ppmi8", "ppmi16", "ppmi32"]:
        V = np.load(f"vin/V_{src}_{tag}.npy").astype(float); Vi = V[items].reshape(-1, 10, V.shape[1])
        S = np.einsum("eik,ejk->eij", Vi, Vi); S[:, np.arange(10), np.arange(10)] = np.nan; acc = acc + G.within(np.nanmean(S, 2).ravel())
    return G.within(acc)
G7 = {"gA5": 0.0375, "tb14max": 0.0175, "limpctr": 0.01625, "anti10": 0.01875, "cdm": -0.0125}
# ---- VAL
fv = {"gA5": f"{C}/box1c_gA5comp_dm_va.npy", "tb14max": f"{C}/box2_gE_tb14max_va.npy", "limpctr": f"{C}/box1c_gA_i_limp_x_i_ctr_W_va.npy", "anti10": f"{C}/box1c_anti10_add_va.npy", "cdm": f"{C}/jules_cdm_va.npy"}
bv = G.base_of("vin/dl/box2_PROBE_P5_va.npy") + sum(G7[k] * z(L(p)) for k, p in fv.items())
cv = {k: G.within(L(f"vin/out/vincent_{k}_va.npy")) for k in ("slatesim", "slateattlf", "avg3pop", "avg3ctr")}
cv["mycdm8"] = mycdm("val", T["r_item"][Z["va_rowidx"]].astype(np.int64))
# ---- D6
f6 = {"gA5": "vin/dl/box1c_gA5comp_dm_d6.npy", "tb14max": "vin/dl/box2_tb14max_d6.npy", "limpctr": "vin/dl/box1c_gA_i_limp_x_i_ctr_W_d6.npy", "anti10": "vin/dl/box1c_anti10_add_d6.npy", "cdm": "vin/dl/jules_cdm_meansim_d6.npy"}
y6 = np.load("vin/dl/box5_d6_y.npy").astype(int); E6 = len(y6) // 10; r = np.random.default_rng(0); S6 = []
for _ in range(2):
    h = np.repeat(r.random(E6) < 0.5, 10); S6 += [h, ~h]
b6 = G.pr(L("vin/dl/box5_d6_base_va.npy")); X6 = [z(L("vin/dl/magpie_d6_f24.npy")), z(L("vin/dl/magpie_d6_r102.npy")), z(L("vin/dl/wolf_w6b_d6.npy"))]
R6 = sum(G7[k] * z(L(p)) for k, p in f6.items()); GA = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27]
def A6(tr):
    g = [0.18, 0.0, 0.15]
    for _ in range(2):
        for j in range(3): g[j] = max(GA, key=lambda v: AUC(y6[tr], (b6 + sum((v if i == j else g[i]) * X6[i] for i in range(3)))[tr]))
    return b6 + sum(g[i] * X6[i] for i in range(3)) + R6
B6 = [A6(tr) for tr in S6]
c6 = {k: G.within(L(f"vin/out/vincent_{k}_d6.npy")) for k in ("slatesim", "slateattlf", "avg3pop", "avg3ctr")}
c6["mycdm8"] = mycdm("d6", T["r_item"][np.load("vin/dl/magpie_d6_rows.npy")].astype(np.int64))
def g6(c):
    ds, gs = [], []
    for k, tr in enumerate(S6):
        b = B6[k]; te = ~tr; a = [AUC(y6[tr], b[tr] + g * c[tr]) for g in G.GRID]; g = float(G.GRID[int(np.argmax(a))])
        ds.append(AUC(y6[te], b[te] + g * c[te]) - AUC(y6[te], b[te])); gs.append(g)
    return np.array(ds), gs
for k in cv:
    dv, gv, ov = G.gate(bv, cv[k]); P, _ = G.boot(ov[1], bv, B=1000); d6, gg6 = g6(c6[k])
    ok = (dv[2:] > 0).all() and (d6[2:] > 0).all() and np.sign(np.median(gv)) == np.sign(np.median(gg6)) != 0 and P >= 0.85
    print(f"{k:10s} VAL [{' '.join(f'{x*1e6:.0f}' for x in dv)}]e-6 all {dv.mean():+.6f} g~{np.median(gv):+.3f} P {P:.3f} | D6 [{' '.join(f'{x*1e6:.0f}' for x in d6)}]e-6 all {d6.mean():+.6f} g~{np.median(gg6):+.3f}" + ("  PASS" if ok else "  fail"), flush=True)
