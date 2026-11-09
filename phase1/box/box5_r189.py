#!/usr/bin/env python3
"""R189 (box5, pre-registered 18:4x) = M1 LATER-CUT, WEIGHTS half: refit P5's Caruana counts on the C6 (d6) blend.
Caruana = box3_r170_gate.py's procedure (greedy 48 steps on the blend's own AUC, members as given in box3_r171_X_d6 / box3_r170_X_c4),
held members (no C6 build) keep P5's counts, the remaining steps picked on the AVAILABLE-only blend's AUC (box3's caruana_held form),
BAG 16 (each bag = a random half of the fit events, rng 1000 + b). Cross-fit on d6 event halves (rng 0): fit {0} read {1} and vice versa,
FRESH d6 events only (not in the C4 pool). Reads: held-out-half d6 fresh AUC of the P5-like and B+L22-like scores with refit vs P5 counts;
val read of the refit-on-all-d6 counts (C4 X, + P5's non-blend part; acceptance: P5 counts reproduce P5_va). Leg 5 n/a (a reweighting).
"""
import json, multiprocessing as mp
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

D = "../box5_dl/"; R = D + "rayd6/"
W = json.load(open(R + "r170_final_weights.json")); names = W["names"]; wP5 = np.array(W["w_p5_control_all_c4"], float)
HELD = [j for j, n in enumerate(names) if n in W["held"]]; AV = [j for j in range(len(names)) if j not in HELD]; assert len(HELD) == 11 and len(AV) == 18
T = np.load("data/train.npz"); r_ev = T["r_ev"]; PZ = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = PZ["va_rowidx"]; y = PZ["y_va"].astype(int)
X6 = np.load(R + "box3_r171_X_d6.npy").astype(np.float64); assert np.isnan(X6[:, HELD]).all() and not np.isnan(X6[:, AV]).any()
d6rows = np.load("box/work/box5_r152/box5_d6_rows.npy"); y6 = np.load("box/work/box5_r152/box5_d6_y.npy").astype(int); N6 = len(y6); E6 = N6 // 10
evs = r_ev[vri].reshape(-1, 10)[:, 0]; ev6 = r_ev[d6rows].reshape(-1, 10)[:, 0]; fresh_ev = ~np.isin(ev6, evs)
ld = lambda f: np.load(f).astype(np.float64).ravel(); pr6 = lambda c: norm.ppf(rankdata(c) / (N6 + 1))
off6 = 0.07 * ld(R + "box1_f24n_sig0_d6.npy") + 0.02 * ld(D + "d6/magpie_d6_r102.npy") + ld(R + "box5_r95off_d6.npy") + 0.034 * ld(D + "d6/wolf_w6b_d6.npy")
def blend_av(X, cnt): w = cnt[AV]; return (X[:, AV] * w).sum(1) / w.sum()
def p5like(cnt): return pr6(blend_av(X6, cnt)) + off6
# B+L22-like d6 = the R187 chain on top of the P5-like score (pieces / J6 / L22 as box/box5_r187.py)
P = D + "p78/"; C = D + "d6/clean/"
def zpiece(va, other): m, s = va.mean(), va.std(); zv = (va - m) / s; lo, hi = np.percentile(zv, [0.1, 99.9]); return np.clip((other - m) / s, lo, hi)
def zval(va, other): lo, hi = np.percentile(va, [0.1, 99.9]); v = np.clip(va, lo, hi); return (np.clip(other, lo, hi) - v.mean()) / v.std()
PIECES = [(0.4 * 1.1, None, D + "d6/box4_L1_d6.npy", True), (-0.0125 * 1.25, P + "jules_cdm_va.npy", D + "d6/jules_cdm_meansim_d6.npy", False),
          (0.01875 * 0.8, P + "box1c_anti10_add_va.npy", C + "box1c_anti10_add_d6.npy", False), (0.01625 * 0.45, P + "box1c_gA_i_limp_x_i_ctr_W_va.npy", C + "box1c_gA_i_limp_x_i_ctr_W_d6.npy", False)]
PC6 = sum(g * (ld(df) if raw else zpiece(ld(vf), ld(df))) for g, vf, df, raw in PIECES); J6d = ld(D + "r187/box1_j6n16_d6.npy")
L22d = zval(ld(D + "l22/x/data/r8/d6/lev2_L22B30_va.npy"), ld(D + "l22/x/data/r8/d6/lev2_L22B30_d6.npy"))
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
def bl22like(s5): return pr(0.25 * pr(s5) + 1.25 * pr(s5 + PC6) - 0.5 * pr(s5 + 0.025 * J6d)) + 0.79 * 0.010 * L22d
def rows_of(ev_mask): return (np.flatnonzero(ev_mask)[:, None] * 10 + np.arange(10)).ravel()
def caruana_av(Xs, ys, steps=48):   # box3 caruana_held: held counts fixed at P5's; remaining steps on the available-only blend AUC
    cnt = np.zeros(len(names)); cnt[HELD] = wP5[HELD]; cur = np.zeros(len(ys)); t = 0
    for _ in range(int(steps - cnt[HELD].sum())):
        j = max(AV, key=lambda j: AUC(ys, (cur * t + Xs[:, j]) / (t + 1))); cnt[j] += 1; cur = (cur * t + Xs[:, j]) / (t + 1); t += 1
    return cnt
def bag_fit(args):
    fit_ev, b = args; r = np.random.default_rng(1000 + b).random(len(fit_ev)) < 0.5; i = rows_of(np.isin(np.arange(E6), fit_ev[r]))
    return caruana_av(X6[i], y6[i])
def fit_on(fit_ev):
    with mp.get_context("fork").Pool(16) as Pl: ws = Pl.map(bag_fit, [(fit_ev, b) for b in range(16)])
    return np.mean(ws, 0)
def boot(a, b, yy, ev_idx, n=300, seed=1):
    rb = np.random.default_rng(seed); r10 = np.arange(10)
    bs = np.array([(lambda i: AUC(yy[i], a[i]) - AUC(yy[i], b[i]))((e[:, None] * 10 + r10).ravel()) for e in (ev_idx[rb.integers(0, len(ev_idx), len(ev_idx))] for _ in range(n))])
    return (bs > 0).mean(), np.percentile(bs, 10)
if __name__ == "__main__":
    print(f"P5 counts: held {wP5[HELD].sum():.2f} / avail {wP5[AV].sum():.2f} of {wP5.sum():.2f}", flush=True)
    h = np.random.default_rng(0).random(E6) < 0.5; halves = [np.flatnonzero(h & fresh_ev), np.flatnonzero(~h & fresh_ev)]
    base5, baseB = p5like(wP5), bl22like(p5like(wP5))
    for k in (0, 1):
        cnt = fit_on(halves[k]); te = halves[1 - k]; it = rows_of(np.isin(np.arange(E6), te))
        s5, sB = p5like(cnt), bl22like(p5like(cnt)); d5 = AUC(y6[it], s5[it]) - AUC(y6[it], base5[it]); dB = AUC(y6[it], sB[it]) - AUC(y6[it], baseB[it])
        P5_, q5 = boot(s5, base5, y6, te); PB, qB = boot(sB, baseB, y6, te)
        top = sorted([(names[j], round(cnt[j], 2), round(wP5[j], 2)) for j in AV], key=lambda x: -abs(x[1] - x[2]))[:6]
        print(f"fit half {k} -> read half {1 - k} (fresh d6 events {len(te):,}): P5-like {d5:+.6f} (P {P5_:.2f} p10 {q5:+.6f}) | B+L22-like {dB:+.6f} (P {PB:.2f} p10 {qB:+.6f}) | biggest moves (name, refit, P5) {top}", flush=True)
    allfresh = np.flatnonzero(fresh_ev); cntA = fit_on(allfresh); json.dump({"names": names, "w_p5": wP5.tolist(), "w_r189_d6": cntA.tolist()}, open("box/work/r187/r189_weights.json", "w"), indent=1)
    X4 = np.load(R + "box3_r170_X_c4.npy").astype(np.float64); NB = ld(R + "box3_P5_nonblend_va.npy"); p5va = ld(D + "c13s/box2_PROBE_P5_va.npy"); N = len(y)
    wb = lambda w: (X4 * w).sum(1) / w.sum(); prv = lambda c: norm.ppf(rankdata(c) / (N + 1))
    acc = prv(wb(wP5)) + NB; print(f"acceptance val: P5 counts + nonblend vs P5_va: max |d| {np.abs(acc - p5va).max():.2e}, corr {np.corrcoef(acc, p5va)[0, 1]:.6f}", flush=True)
    v5 = prv(wb(cntA)) + NB; print(f"VAL read of the all-d6 refit counts: P5' {AUC(y, v5):.6f} vs P5 {AUC(y, acc):.6f} -> {AUC(y, v5) - AUC(y, acc):+.6f} (secondary: val fit P5's counts in-sample)", flush=True)
    print("weights saved box/work/r187/r189_weights.json", flush=True)
