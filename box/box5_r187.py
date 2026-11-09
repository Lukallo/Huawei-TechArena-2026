#!/usr/bin/env python3
"""R187 (box5, pre-registered 18:2x) = JOB-adarsh-r8-6: SRS5 swap for L22 in B+L22, and the C2 carry rider (d6 only).
Builds the B+L22 BASE val / d6 sides from the posted recipes (also released, box4 18:20 blocker):
  P11c = P5 + g·w(z) over its 4 pieces (box3's build_ratkoV95 transform: VAL mean / sd, VAL 0.1/99.9 clip, L1 raw), P10 = P5 + 0.025·J6,
  B = 0.25·pr(P5) + 1.25·pr(P11c) − 0.5·pr(P10), B+L22 = pr(B) + 0.79·0.010·z(L22B30) (raymond_add_col: pr = probit((rank−0.5)/n), z = VAL clip+std).
  d6 side: box5's port of tyler's ray_d6.py P5-like base (+ the same pieces at C6, J6 at C6). Acceptance: RAY val 0.819530, RAY-like d6 fresh 0.844222.
Legs per the pre-registration; prints everything; saves the base columns under box/work/r187/.
"""
import json, os
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

D = "../box5_dl/"; O = "box/work/r187/"; os.makedirs(O, exist_ok=True)
T = np.load("data/train.npz"); r_ev = T["r_ev"]; PZ = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = PZ["va_rowidx"]; y = PZ["y_va"].astype(int); N = len(y)
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x)); ld = lambda f: np.load(f).astype(np.float64).ravel()
def zval(va, other):   # raymond_add_col / build_ratkoV95 convention: VAL 0.1/99.9 clip, VAL clipped mean / sd
    lo, hi = np.percentile(va, [0.1, 99.9]); v = np.clip(va, lo, hi); return (np.clip(other, lo, hi) - v.mean()) / v.std()
def zpiece(va, other):  # build_ratkoV95: z with VAL mean / sd, then clip at VAL 0.1/99.9 of z
    m, s = va.mean(), va.std(); zv = (va - m) / s; lo, hi = np.percentile(zv, [0.1, 99.9]); return np.clip((other - m) / s, lo, hi)
P = D + "p78/"; C = D + "d6/clean/"
PIECES = {"L1": (0.4 * 1.1, D + "d6/box4_L1_va.npy", D + "d6/box4_L1_d6.npy", True), "cdm": (-0.0125 * 1.25, P + "jules_cdm_va.npy", D + "d6/jules_cdm_meansim_d6.npy", False),
          "anti10": (0.01875 * 0.8, P + "box1c_anti10_add_va.npy", C + "box1c_anti10_add_d6.npy", False), "limp": (0.01625 * 0.45, P + "box1c_gA_i_limp_x_i_ctr_W_va.npy", C + "box1c_gA_i_limp_x_i_ctr_W_d6.npy", False)}
# ---------------- VAL side ----------------
p5 = ld(D + "c13s/box2_PROBE_P5_va.npy"); p9 = ld(D + "p9/box2_PROBE_P9_va.npy"); p10 = ld(D + "p10/box2_PROBE_P10_va.npy")
off_v = sum(g * (ld(vf) if raw else zpiece(ld(vf), ld(vf))) for g, vf, _, raw in PIECES.values()); p11 = p5 + off_v
ray = 0.6 * pr(p5) + 0.4 * pr(p9); a_ray = AUC(y, ray); print(f"acceptance RAY val {a_ray:.6f} (published 0.819530)", flush=True); assert abs(a_ray - 0.819530) < 2e-6
B = 0.25 * pr(p5) + 1.25 * pr(p11) - 0.5 * pr(p10)
X = D + "l22/x/data/r8/d6/"; S = D + "srs5/x/data/"
L22v = ld(X + "lev2_L22B30_va.npy"); SRSv = ld(S + "r8/d6/lev3/lev3_SRS5_va.npy")
BL = pr(B) + 0.79 * 0.010 * zval(L22v, L22v); BS = pr(B) + 0.79 * 0.010 * zval(SRSv, SRSv)
print(f"val AUC: P5 {AUC(y, p5):.6f} | P11c {AUC(y, p11):.6f} | P10 {AUC(y, p10):.6f} | B {AUC(y, B):.6f} | B+L22 {AUC(y, BL):.6f} | B+SRS5 {AUC(y, BS):.6f}", flush=True)
np.save(O + "box5_BL22_va.npy", BL.astype(np.float32)); np.save(O + "box5_B_va.npy", B.astype(np.float32))
# ---------------- d6 side ----------------
d6rows = np.load("box/work/box5_r152/box5_d6_rows.npy"); y6 = np.load("box/work/box5_r152/box5_d6_y.npy").astype(int); N6 = len(y6)
evs = r_ev[vri].reshape(-1, 10)[:, 0]; ev6 = r_ev[d6rows].reshape(-1, 10)[:, 0]; fresh = np.repeat(~np.isin(ev6, evs), 10)
R = D + "rayd6/"; X6 = np.load(R + "box3_r171_X_d6.npy").astype(float); wv = np.array(json.load(open(R + "r170_final_weights.json"))["w_p5_control_all_c4"]); av = ~np.isnan(X6).any(0)
p5d = norm.ppf(rankdata((X6[:, av] * wv[av]).sum(1) / wv[av].sum()) / (N6 + 1)) + 0.07 * ld(R + "box1_f24n_sig0_d6.npy") + 0.02 * ld(D + "d6/magpie_d6_r102.npy") + ld(R + "box5_r95off_d6.npy") + 0.034 * ld(D + "d6/wolf_w6b_d6.npy")
P9C = {"gA5": (0.0375, P + "box1c_gA5comp_dm_va.npy", C + "box1c_gA5comp_dm_d6.npy", False), "tb14": (0.0175, P + "box2_gE_tb14max_va.npy", D + "d6/box2_tb14max_d6.npy", False),
       "limp": (0.01625, P + "box1c_gA_i_limp_x_i_ctr_W_va.npy", C + "box1c_gA_i_limp_x_i_ctr_W_d6.npy", False), "anti10": (0.01875, P + "box1c_anti10_add_va.npy", C + "box1c_anti10_add_d6.npy", False),
       "cdm": (-0.0125, P + "jules_cdm_va.npy", D + "d6/jules_cdm_meansim_d6.npy", False), "L1": (0.4, None, D + "d6/box4_L1_d6.npy", True)}
p9d = p5d + sum(g * (ld(df) if raw else zpiece(ld(vf), ld(df))) for g, vf, df, raw in P9C.values())
pr6 = lambda c: norm.ppf(rankdata(c) / (N6 + 1)); rayd = 0.6 * pr6(p5d) + 0.4 * pr6(p9d); a_rd = AUC(y6[fresh], rayd[fresh])
print(f"acceptance RAY-like d6 fresh {a_rd:.6f} (published 0.844222)", flush=True); assert abs(a_rd - 0.844222) < 2e-6
p11d = p5d + sum(g * (ld(df) if raw else zpiece(ld(vf), ld(df))) for g, vf, df, raw in PIECES.values()); p10d = p5d + 0.025 * ld(D + "r187/box1_j6n16_d6.npy")
Bd = 0.25 * pr(p5d) + 1.25 * pr(p11d) - 0.5 * pr(p10d)
L22d = ld(X + "lev2_L22B30_d6.npy"); SRSd = ld(S + "r8/d6/lev3/lev3_SRS5_d6.npy"); C2d = ld(S + "fable5_carry_d6.npy")
BLd = pr(Bd) + 0.79 * 0.010 * zval(L22v, L22d); BSd = pr(Bd) + 0.79 * 0.010 * zval(SRSv, SRSd)
np.save(O + "box5_BL22_d6.npy", BLd.astype(np.float32)); np.save(O + "box5_d6_fresh_mask.npy", fresh)
print(f"d6 fresh AUC: P5-like {AUC(y6[fresh], p5d[fresh]):.6f} | B-like {AUC(y6[fresh], Bd[fresh]):.6f} | B+L22-like {AUC(y6[fresh], BLd[fresh]):.6f}", flush=True)
# ---------------- legs ----------------
wd = ld(D + "r187/vincent_delayw_va.npy"); wa = ld(D + "r187/butch_actw4d_fine_va.npy"); E = N // 10; rng = np.random.default_rng(0)
halves = [];
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
def boot(a, b, yy, idx_ev, n=300, seed=1):   # 300 resamples (declared at run time for speed; P vs 0.85 resolves)
    rb = np.random.default_rng(seed); r10 = np.arange(10)
    bs = np.array([(lambda i: AUC(yy[i], a[i]) - AUC(yy[i], b[i]))((e[:, None] * 10 + r10).ravel()) for e in (idx_ev[rb.integers(0, len(idx_ev), len(idx_ev))] for _ in range(n))])
    return (bs > 0).mean(), np.percentile(bs, 10)
def shuffle_cost(base, col_z, g, yy, k=5):   # within-event permutation of the rider column: pure-variance cost at this g
    rs = np.random.default_rng(7); out = []
    for _ in range(k):
        zz = col_z.reshape(-1, 10).copy(); [rs.shuffle(r) for r in zz]
        out.append(AUC(yy, base + 0.79 * g * zz.ravel()) - AUC(yy, base))
    return float(np.mean(out))
def legs(name, cand, ref, zcol, g, d6c, d6r):
    dv = AUC(y, cand) - AUC(y, ref); hv = [AUC(y[h], cand[h]) - AUC(y[h], ref[h]) for h in halves]
    P_, p10 = boot(cand, ref, y, np.arange(E)); ddw = AUC(y, cand, sample_weight=wd) - AUC(y, ref, sample_weight=wd); daw = AUC(y, cand, sample_weight=wa) - AUC(y, ref, sample_weight=wa)
    cost = shuffle_cost(pr(B), zcol, g, y); idx6 = np.flatnonzero(fresh[::10]); d6 = AUC(y6[fresh], d6c[fresh]) - AUC(y6[fresh], d6r[fresh]); P6, p106 = boot(d6c, d6r, y6, idx6)
    print(f"{name}: VAL {dv:+.6f} halves [{' '.join(f'{x:+.6f}' for x in hv)}] boot P {P_:.3f} p10 {p10:+.6f} | delay-w {ddw:+.6f} | act-w {daw:+.6f} | "
          f"shuffle cost {cost:+.6f} (net {dv:+.6f} vs 2x {2 * abs(cost):.6f}) | D6 fresh {d6:+.6f} boot P {P6:.3f} p10 {p106:+.6f}", flush=True)
legs("ARM S: B+SRS5@0.010 vs B+L22 (swap)", BS, BL, zval(SRSv, SRSv), 0.010, BSd, BLd)
legs("(record) B+SRS5@0.010 vs B (SRS5 alone on B)", BS, pr(B), zval(SRSv, SRSv), 0.010, BSd, pr(Bd))
legs("(record) B+L22@0.010 vs B (L22 alone on B, the shipped step)", BL, pr(B), zval(L22v, L22v), 0.010, BLd, pr(Bd))
c2d = BLd + 0.79 * (-0.010) * (C2d - C2d.mean()) / C2d.std(); idx6 = np.flatnonzero(fresh[::10])
d6 = AUC(y6[fresh], c2d[fresh]) - AUC(y6[fresh], BLd[fresh]); P6, p106 = boot(c2d, BLd, y6, idx6)
print(f"ARM C2: B+L22 + C2@-0.010, D6 ONLY (declared): fresh {d6:+.6f} boot P {P6:.3f} p10 {p106:+.6f} (C2 z on its own d6 constants: it has no val side by construction)", flush=True)
