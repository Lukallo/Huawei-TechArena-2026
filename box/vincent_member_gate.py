#!/usr/bin/env python3
"""vincent: independent TWO-PERIOD verifier for a new blend MEMBER (R157 family), Marsellus 04:33.
VAL (BASE env, default P5 val side box2_PROBE_P5_va 6653aceb [was P7 until 08:08]; house halves rng 0, select {0,1} / confirm {2,3}, confirm-stitched 1000 boot):
  SWAP-proxy : P7 + g * (pr(new) - pr(old))           g per train half in [0, 0.3]   (replacing old by new inside the rank blend)
  ADD        : P7 + g * resid(pr(new) | pr(old), P7)  g per train half in [-0.1, 0.3]
D6 (optional, NEW_D6 [+ OLD_D6]): same arms on A = box5_d6_base + f24 / R102 / W6b (g refit per train half) + P7's fixed rest.
EVAL SUPPORT (optional NEW_EV [+ OLD_EV], eval.npz row order): per eval-day mean / sd of z(new) in VAL-standardised units vs
val days, KS(va, ev), within-slate sd ratio, corr(new, old) va vs ev.
  OLD=<old_va.npy> NEW=<new_va.npy> [NEW_EV=.. OLD_EV=.. NEW_D6=.. OLD_D6=..] python box/vincent_member_gate.py"""
import os, sys; sys.path.insert(0, "box"); import numpy as np
import vincent_gate as G
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score as AUC
L = lambda p: np.load(p).astype(float).ravel(); E_ = os.environ.get
def z(a): a = (a - a.mean()) / a.std(); lo, hi = np.percentile(a, [0.1, 99.9]); return np.clip(a, lo, hi)
GS = np.array([0, 0.02, 0.04, 0.06, 0.08, 0.1, 0.13, 0.16, 0.2, 0.25, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0]); GA = np.array([-0.1, -0.05, -0.02] + list(GS))
def resid(x, *cs):
    X = np.column_stack(cs + (np.ones(len(x)),)); return x - X @ np.linalg.lstsq(X, x, rcond=None)[0]
def gate(y, b, c, spl, grid):
    ds, gs, out = [], [], np.zeros(len(y))
    for k, tr in enumerate(spl):
        bb = b[k] if isinstance(b, list) else b; te = ~tr
        a = [AUC(y[tr], bb[tr] + g * c[tr]) for g in grid]; g = float(grid[int(np.argmax(a))])
        ds.append(AUC(y[te], bb[te] + g * c[te]) - AUC(y[te], bb[te])); gs.append(g)
        if k >= 2: out[te] = (bb + g * c)[te]
    return np.array(ds), gs, out
def line(nm, ds, gs, P=None):
    return f"{nm:10s} [{' '.join(f'{x*1e6:.0f}' for x in ds)}]e-6 sel {ds[:2].mean():+.6f} conf {ds[2:].mean():+.6f} all {ds.mean():+.6f} g {gs}" + (f" confP {P:.3f}" if P is not None else "")
old, new = L(E_("OLD")), L(E_("NEW")); y = G.y
b7 = L(E_("BASE", "vin/dl/box2_PROBE_P5_va.npy")); po, pn = G.pr(old), G.pr(new)   # 08:08: P5 is the base again (P7 pieces out)
print(f"VAL: AUC old {AUC(y, old):.5f} new {AUC(y, new):.5f} corr {np.corrcoef(po, pn)[0, 1]:.4f}")
ra = resid(pn, po, G.pr(b7)); Wr = G.within(ra, std=False); Br = ra - Wr
arms = [("SWAP", pn - po, GS), ("ADD", z(ra), GA), ("ADD-W", Wr / Wr.std(), GA), ("ADD-B", Br / Br.std(), GA)]
print(f"ADD residual: between-event share of variance {Br.var() / ra.var():.3f}")
for nm, c, grid in arms:
    ds, gs, out = gate(y, b7, c, G.SPL, grid); P, _ = G.boot(out, b7, B=1000); Pph, q10 = G.boot_ph(b7, c, gs, B=1000)
    print("VAL", line(nm, ds, gs, P) + f" | per-half P {Pph:.3f} p10 {q10:+.6f}", flush=True)
if E_("NEW_D6"):
    y6 = np.load("vin/dl/box5_d6_y.npy").astype(int); E6 = len(y6) // 10; r = np.random.default_rng(0); S6 = []
    for _ in range(2):
        h = np.repeat(r.random(E6) < 0.5, 10); S6 += [h, ~h]
    G7 = {"box1c_gA5comp_dm_d6": 0.0375, "box2_tb14max_d6": 0.0175, "box1c_gA_i_limp_x_i_ctr_W_d6": 0.01625, "box1c_anti10_add_d6": 0.01875, "jules_cdm_meansim_d6": -0.0125}
    b6 = G.pr(L("vin/dl/box5_d6_base_va.npy")) + (sum(g * z(L(f"vin/dl/{k}.npy")) for k, g in G7.items()) if E_("REST7") else 0)
    X6 = [z(L("vin/dl/magpie_d6_f24.npy")), z(L("vin/dl/magpie_d6_r102.npy")), z(L("vin/dl/wolf_w6b_d6.npy"))] + ([z(L(E_("R95_D6")))] if E_("R95_D6") else []); GG = [0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.22, 0.27]
    B6 = []
    for tr in S6:
        g = [0.18, 0.0, 0.15] + ([0.1] if E_("R95_D6") else [])
        for _ in range(2):
            for j in range(len(X6)): g[j] = max(GG, key=lambda v: AUC(y6[tr], (b6 + sum((v if i == j else g[i]) * X6[i] for i in range(len(X6))))[tr]))
        B6.append(b6 + sum(g[i] * X6[i] for i in range(len(X6))))
    n6 = G.pr(L(E_("NEW_D6"))); r6 = resid(n6, G.pr(B6[0])); w6 = G.within(r6, std=False); arms = [("ADD", z(r6)), ("ADD-W", w6 / w6.std()), ("ADD-B", (r6 - w6) / (r6 - w6).std())]
    if E_("OLD_D6"): arms.insert(0, ("SWAP", n6 - G.pr(L(E_("OLD_D6")))))
    print(f"D6: AUC new {AUC(y6, n6):.5f}")
    for nm, c in arms:
        ds, gs, _ = gate(y6, B6, c, S6, GS if nm == "SWAP" else GA); print("D6 ", line(nm, ds, gs), flush=True)
if E_("NEW_EV"):
    T = np.load("data/train.npz"); EV = np.load("data/eval.npz"); Z = G.Z
    dv = np.repeat(((T["e_ts"][T["r_ev"][Z["va_rowidx"]]][::10] - 1737676800) // 86400).astype(int), 10)
    de = np.repeat(((EV["e_ts"][EV["r_ev"]][::10] - 1737936000) // 86400).astype(int), 10)
    ne = L(E_("NEW_EV")); m, s = new.mean(), new.std(); A, B = (new - m) / s, (ne - m) / s
    print("EVAL support (val-std units): val d0-2", " ".join(f"{A[dv == k].mean():+.2f}" for k in range(3)), "| ev d0-6", " ".join(f"{B[de == k].mean():+.2f}" for k in range(7)),
          f"| sd ev/va {B.std() / A.std():.3f} within-sd ev/va {B.reshape(-1, 10).std(1).mean() / A.reshape(-1, 10).std(1).mean():.3f} KS {ks_2samp(A, B).statistic:.4f}")
    if E_("OLD_EV"):
        oe = L(E_("OLD_EV")); print(f"corr(new, old) va {np.corrcoef(new, old)[0, 1]:.4f} ev {np.corrcoef(ne, oe)[0, 1]:.4f}")
