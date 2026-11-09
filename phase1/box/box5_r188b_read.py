#!/usr/bin/env python3
"""R188b read (wolf 18:44 pre-reg, BL FIXED 5): SWAP 0.034·W6b → 0.034·W6b-RC inside P5, propagated through the B+L22 chain
(P11c = P5 + pieces, P10 = P5 + 0.025·J6, B = 0.25·pr(P5) + 1.25·pr(P11c) − 0.5·pr(P10), + 0.79·0.010·z(L22B30)), on val and d6.
Decision line = RC vs the shipped W6b (f35f2475 / wolf_w6b_d6); attribution line = RC vs RC0 (same refit, no calibration).
Legs: val std (+ house halves rng 0, per-half 300 boot), delay-w (0cdf0336), activity-w (bd621b61), d6 fresh (+ boot). mia second look: P ≥ 0.95.
"""
import json
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

D = "../box5_dl/"; Wd = "box/work/w6rc/"; R = D + "rayd6/"
ld = lambda f: np.load(f).astype(np.float64).ravel(); pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
def wcol(rc, side):   # wolf_avg: mean p over the 2 IS seeds, std(logit p) over this side's rows
    p = np.mean([np.load(Wd + f"w6_raw_{rc}_bl5_sa0.5_s{s}_{side}.npz.npy")[0].astype(np.float64) for s in (0, 1)], 0); l = np.log(p + 1e-9) - np.log(1 - p + 1e-9); return (l - l.mean()) / l.std()
def zpiece(va, other): m, s = va.mean(), va.std(); zv = (va - m) / s; lo, hi = np.percentile(zv, [0.1, 99.9]); return np.clip((other - m) / s, lo, hi)
def zval(va, other): lo, hi = np.percentile(va, [0.1, 99.9]); v = np.clip(va, lo, hi); return (np.clip(other, lo, hi) - v.mean()) / v.std()
P = D + "p78/"; C = D + "d6/clean/"
PIECES = [(0.4 * 1.1, D + "d6/box4_L1_va.npy", D + "d6/box4_L1_d6.npy", True), (-0.0125 * 1.25, P + "jules_cdm_va.npy", D + "d6/jules_cdm_meansim_d6.npy", False),
          (0.01875 * 0.8, P + "box1c_anti10_add_va.npy", C + "box1c_anti10_add_d6.npy", False), (0.01625 * 0.45, P + "box1c_gA_i_limp_x_i_ctr_W_va.npy", C + "box1c_gA_i_limp_x_i_ctr_W_d6.npy", False)]
# ---- val ----
T = np.load("data/train.npz"); r_ev = T["r_ev"]; PZ = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = PZ["va_rowidx"]; y = PZ["y_va"].astype(int); N = len(y); E = N // 10
p5 = ld(D + "c13s/box2_PROBE_P5_va.npy"); p10 = ld(D + "p10/box2_PROBE_P10_va.npy"); Wsh = ld(D + "vaswap/wolf_w6b_va.npy")
offv = sum(g * (ld(vf) if raw else zpiece(ld(vf), ld(vf))) for g, vf, _, raw in PIECES); L22v = ld(D + "l22/x/data/r8/d6/lev2_L22B30_va.npy"); zL = zval(L22v, L22v)
def bl22_va(wcolumn):
    d = 0.034 * (wcolumn - Wsh); s5 = p5 + d; return pr(0.25 * pr(s5) + 1.25 * pr(s5 + offv) - 0.5 * pr(p10 + d)) + 0.79 * 0.010 * zL
base = bl22_va(Wsh); ref = ld("box/work/r187/box5_BL22_va.npy"); print(f"val B+L22 rebuilt {AUC(y, base):.6f} (released 0.819550), corr with released {np.corrcoef(base, ref)[0, 1]:.6f}", flush=True)
VRC, VR0 = wcol("rc", "va"), wcol("rc0", "va"); cRC, cR0 = bl22_va(VRC), bl22_va(VR0)
# ---- d6 ----
d6rows = np.load("box/work/box5_r152/box5_d6_rows.npy"); y6 = np.load("box/work/box5_r152/box5_d6_y.npy").astype(int); N6 = len(y6)
fresh = np.load("box/work/r187/box5_d6_fresh_mask.npy"); pr6 = lambda c: norm.ppf(rankdata(c) / (N6 + 1))
X6 = np.load(R + "box3_r171_X_d6.npy").astype(float); wv = np.array(json.load(open(R + "r170_final_weights.json"))["w_p5_control_all_c4"]); av = ~np.isnan(X6).any(0)
blend6 = pr6((X6[:, av] * wv[av]).sum(1) / wv[av].sum()); Wsh6 = ld(D + "d6/wolf_w6b_d6.npy")
off_rest6 = 0.07 * ld(R + "box1_f24n_sig0_d6.npy") + 0.02 * ld(D + "d6/magpie_d6_r102.npy") + ld(R + "box5_r95off_d6.npy")
PC6 = sum(g * (ld(df) if raw else zpiece(ld(vf), ld(df))) for g, vf, df, raw in PIECES); J6d = ld(D + "r187/box1_j6n16_d6.npy")
zL6 = zval(L22v, ld(D + "l22/x/data/r8/d6/lev2_L22B30_d6.npy"))
def bl22_d6(wcolumn):
    s5 = blend6 + off_rest6 + 0.034 * wcolumn; return pr(0.25 * pr(s5) + 1.25 * pr(s5 + PC6) - 0.5 * pr(s5 + 0.025 * J6d)) + 0.79 * 0.010 * zL6
b6 = bl22_d6(Wsh6); ref6 = ld("box/work/r187/box5_BL22_d6.npy"); print(f"d6 B+L22 rebuilt fresh {AUC(y6[fresh], b6[fresh]):.6f} (released 0.844306), corr {np.corrcoef(b6, ref6)[0, 1]:.6f}", flush=True)
DRC, DR0 = wcol("rc", "rows6"), wcol("rc0", "rows6"); dRC, dR0 = bl22_d6(DRC), bl22_d6(DR0)
# ---- legs ----
wd = ld(D + "r187/vincent_delayw_va.npy"); wa = ld(D + "r187/butch_actw4d_fine_va.npy"); rng = np.random.default_rng(0); halves = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
def boot(a, b, yy, ev_idx, n=300, seed=1):
    rb = np.random.default_rng(seed); r10 = np.arange(10)
    bs = np.array([(lambda i: AUC(yy[i], a[i]) - AUC(yy[i], b[i]))((e[:, None] * 10 + r10).ravel()) for e in (ev_idx[rb.integers(0, len(ev_idx), len(ev_idx))] for _ in range(n))])
    return (bs > 0).mean(), np.percentile(bs, 10)
def legs(name, cv, rv, c6, r6):
    dv = AUC(y, cv) - AUC(y, rv); hv = [AUC(y[h], cv[h]) - AUC(y[h], rv[h]) for h in halves]; Pv, qv = boot(cv, rv, y, np.arange(E))
    ddw = AUC(y, cv, sample_weight=wd) - AUC(y, rv, sample_weight=wd); daw = AUC(y, cv, sample_weight=wa) - AUC(y, rv, sample_weight=wa)
    i6 = np.flatnonzero(fresh[::10]); d6 = AUC(y6[fresh], c6[fresh]) - AUC(y6[fresh], r6[fresh]); P6, q6 = boot(c6, r6, y6, i6)
    print(f"{name}: VAL {dv:+.6f} halves [{' '.join(f'{x:+.6f}' for x in hv)}] boot P {Pv:.3f} p10 {qv:+.6f} | delay-w {ddw:+.6f} | act-w {daw:+.6f} | D6 fresh {d6:+.6f} boot P {P6:.3f} p10 {q6:+.6f}", flush=True)
legs("DECISION  RC vs shipped W6b", cRC, base, dRC, b6)
legs("ATTRIBUTION  RC vs RC0", cRC, cR0, dRC, dR0)
legs("(record) RC0 vs shipped W6b (the refit alone)", cR0, base, dR0, b6)
