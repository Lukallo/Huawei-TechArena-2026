#!/usr/bin/env python3
"""box4 R174 (Marsellus 12:51 / 12:57; design = vincent's 12:45 pre-registration, implemented independently, committed before any read).
Members X = box3_r170_X_c4.npy (17a828f7; 29 cols, pool va order, rank-normalised on C4), post form = probit(rank(blend)) + box3_P5_nonblend_va
(0b9b8168 = R + 0.105 J + OFF_P5, frozen). Activity = #events of the row's user in the SAME 4-day window before the cut: val [T0, C4).
Groups LIGHT 0-3 (cold = 0 reported as its own row), MEDIUM 4-10, HEAVY >= 11.
CONTROL = one Caruana-48 (box3_r170_gate.caruana, unbagged) on the house train half, all rows; ARM = three Caruana-48, one per group on that group's
train-half rows; each row blended with its group's weights. Both: blend on all val rows, probit(rank) over all rows + nonblend; AUC on the test half.
House halves rng(0) x 2 reps: select {0,1} / confirm {2,3}. Per-half bootstrap (1000 event resamples within each confirm half, mean of the 2).
Reads (all reported): standard val (decides); delay-weighted val (vincent_delayw_va 0cdf0336); per-group delta (light / cold / medium / heavy);
per val delay day d0 / d1 / d2; activity-weighted val with matched-window group shares (eval [C3, C7) / val [T0, C4)) = RECORD ONLY (the
cleared activity file isn't posted yet; Marsellus 12:46 suspends that leg).   python box/box4_r174.py
"""
import json
import sys
from multiprocessing import Pool

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

T0, DAY = 1737331200, 86400; C3, C4, C7 = T0 + 3 * DAY, T0 + 4 * DAY, T0 + 7 * DAY
R = "../box4_r98/r174"; X = np.load(f"{R}/box3_r170_X_c4.npy").astype(np.float64); NB = np.load(f"{R}/box3_P5_nonblend_va.npy").astype(np.float64).ravel()
DW = np.load(f"{R}/vincent_delayw_va.npy").astype(np.float64).ravel()
Zp = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Zp["y_va"].astype(int); vri = Zp["va_rowidx"]; N = len(y); NE = N // 10
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); eu, ets = T["e_user"].astype(np.int64), T["e_ts"]; NU = int(max(eu.max(), E["e_user"].max())) + 1
def cnt(lo, hi): m = (ets >= lo) & (ets < hi); return np.bincount(eu[m], minlength=NU)
act = cnt(T0, C4)[T["r_user"][vri].astype(np.int64)]
grp = np.where(act <= 3, 0, np.where(act <= 10, 1, 2)); cold = act == 0
xe = cnt(C3, C7)[E["r_user"].astype(np.int64)]; ge = np.where(xe <= 3, 0, np.where(xe <= 10, 1, 2))
sv, se = np.bincount(grp, minlength=3) / N, np.bincount(ge, minlength=3) / len(ge); AW = (se / sv)[grp]
day = ((ets[T["r_ev"][vri]] - C4) // DAY).astype(int)
print(f"groups (light / medium / heavy) val {np.round(sv, 3)} eval {np.round(se, 3)}; cold val {cold.mean():.3f}", flush=True)
def caruana(parts, steps=48):   # = box3_r170_gate.caruana
    cnt_ = np.zeros(parts[0][0].shape[1]); cur = [np.zeros(len(p[1])) for p in parts]
    for t in range(steps):
        def obj(j): return sum(wt * AUC(yy, (c * t + Xx[:, j]) / (t + 1)) for (Xx, yy, wt), c in zip(parts, cur))
        j = max(range(len(cnt_)), key=obj); cnt_[j] += 1; cur = [(c * t + Xx[:, j]) / (t + 1) for (Xx, _, _), c in zip(parts, cur)]
    return cnt_
r = np.random.default_rng(0); H = []
for _ in range(2):
    h = np.repeat(r.random(NE) < 0.5, 10); H += [h, ~h]
def fit(job):
    k, g = job; tr = H[k] if g is None else H[k] & (grp == g)
    return k, g, caruana([(X[tr], y[tr], 1.0)])
post = lambda b: norm.ppf(rankdata(b) / (N + 1)) + NB
def wauc(yy, s, w):
    o = np.argsort(s, kind="mergesort"); _, inv = np.unique(s[o], return_inverse=True)
    wp = np.bincount(inv, w[o] * yy[o]); wn = np.bincount(inv, w[o] * (1 - yy[o])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
if __name__ == "__main__":
    jobs = [(k, g) for k in range(4) for g in (None, 0, 1, 2)]
    with Pool(16) as P: res = P.map(fit, jobs)
    W = {(k, g): w for k, g, w in res}
    out = {"std": [], "dw": [], "aw": [], "grp": [], "cold": [], "day": []}; SC, SA = [], []
    for k in range(4):
        te = ~H[k]; wc = W[(k, None)]; sc = post(X @ wc / wc.sum())
        ba = np.zeros(N)
        for g in range(3):
            m = grp == g; wg = W[(k, g)]; ba[m] = X[m] @ wg / wg.sum()
        sa = post(ba); SC.append(sc); SA.append(sa)
        out["std"].append(AUC(y[te], sa[te]) - AUC(y[te], sc[te]))
        out["dw"].append(wauc(y[te], sa[te], DW[te]) - wauc(y[te], sc[te], DW[te]))
        out["aw"].append(wauc(y[te], sa[te], AW[te]) - wauc(y[te], sc[te], AW[te]))
        out["grp"].append([AUC(y[te & (grp == g)], sa[te & (grp == g)]) - AUC(y[te & (grp == g)], sc[te & (grp == g)]) for g in range(3)])
        out["cold"].append(AUC(y[te & cold], sa[te & cold]) - AUC(y[te & cold], sc[te & cold]))
        out["day"].append([AUC(y[te & (day == d)], sa[te & (day == d)]) - AUC(y[te & (day == d)], sc[te & (day == d)]) for d in range(3)])
    bt = []
    for k in (2, 3):
        te = ~H[k]; ev = np.flatnonzero(te).reshape(-1, 10); rr = np.random.default_rng(k); b = []
        for _ in range(1000):
            ix = ev[rr.integers(0, len(ev), len(ev))].ravel(); b.append(AUC(y[ix], SA[k][ix]) - AUC(y[ix], SC[k][ix]))
        bt.append(np.array(b))
    bt = (bt[0] + bt[1]) / 2
    f = lambda v: "[" + " ".join(f"{x * 1e6:+.0f}" for x in v) + "]e-6"
    d = np.array(out["std"]); print(f"STANDARD val (decides): {f(d)} sel {d[:2].mean():+.6f} conf {d[2:].mean():+.6f} per-half-boot P {(bt > 0).mean():.3f} p10 {np.percentile(bt, 10):+.6f}", flush=True)
    for key, lab in (("dw", "DELAY-weighted (0cdf0336)"), ("aw", "ACTIVITY-weighted matched shares (RECORD ONLY)")):
        d = np.array(out[key]); print(f"{lab}: {f(d)} conf {d[2:].mean():+.6f}", flush=True)
    G = np.array(out["grp"]); print(f"per group conf (light / medium / heavy): {f(G[2:].mean(0))}; cold conf {np.mean(out['cold'][2:]) * 1e6:+.0f}e-6", flush=True)
    Dd = np.array(out["day"]); print(f"per val day conf (d0 / d1 / d2): {f(Dd[2:].mean(0))}", flush=True)
    print("group Caruana counts (half 2): " + json.dumps({["light", "medium", "heavy"][g]: {n: int(c) for n, c in zip(json.load(open(f'{R}/box3_r170_X_columns.json'))['columns'], W[(2, g)]) if c} for g in range(3)}), flush=True)
    print("R174_BOX4_DONE", flush=True)
