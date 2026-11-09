#!/usr/bin/env python3
"""bob (pre-registered 18:3x UTC 4 Nov): Adarsh r8 RIDER columns on the counted line, 5 legs, from released files only.
BASE = RAY + L22 (the released proxy for B+L22): val  = 0.6·pr(P5_va 6653aceb) + 0.4·pr(P9_va 1e404085) + 0.010·zw(L22B30_va 743adf6e)
                                                 d6   = box3_RAY_d6_base eb2def67 + 0.010·zw(L22B30_d6 f7c23ff0), fresh 31,165 events
ARM  = BASE + g·zw(col), g FIXED in advance (no fit), zw = winsorise 0.1/99.9 + standardise on that side (box3_ray_offset_gate / raymond_add_col form).
Legs: (1) standard val on house halves rng(HSEED) (select {0,1} / confirm {2,3}): both confirm > 0, per-half event bootstrap P >= 0.85, p10 > 0
      (2) delay-weighted 0cdf0336 confirm mean > 0; (3) activity bd621b61 confirm mean > 0;
      (4) d6 fresh: delta > 0, event bootstrap P >= 0.85 (RAY's d6 offsets are frozen inside the released base: the 16:06 refit is not possible
          from released files; declared caveat: riders here are between/within lifts nearly orthogonal to the offsets, L22B30 corr +0.18);
      (5) variance cost: event-shuffle placebo (whole-event permutation of the column, 5 reps, tyler / raymond form) on the full val: net >= 2·|cost|.
  COL=<va>@md5 D6=<d6>@md5 G=0.015 NAME=lev3_SRS5 DL=<dir> HSEED=0 python box/bob_rider_gate.py     [GRID=1 adds a record grid of g]
"""
import hashlib, os
import numpy as np
from scipy.stats import norm, rankdata
DL = os.environ.get("DL", "."); HSEED = int(os.environ.get("HSEED", 0)); G = float(os.environ["G"]); NAME = os.environ["NAME"]
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ld(name, m):
    p = f"{DL}/{name}"; assert md5(p) == m, f"md5 {name} {md5(p)} != {m}"; return np.load(p).astype(np.float64).ravel()
def pinned(s): n, m = s.split("@"); return ld(n, m)
def zw(v):
    lo, hi = np.percentile(v, [0.1, 99.9]); v = np.clip(v, lo, hi); return (v - v.mean()) / v.std()
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
def wauc(yy, s, w=None):
    u, inv = np.unique(s, return_inverse=True)
    if w is None: w = np.ones(len(s))
    wn = np.bincount(inv, weights=w * (~yy), minlength=len(u)); wp = np.bincount(inv, weights=w * yy, minlength=len(u)); cn = np.cumsum(wn) - wn
    return float(np.sum(wp * (cn + 0.5 * wn)) / (wn.sum() * wp.sum()))
Z = np.load(f"{DL}/p5in_adx__pool_rg__pool_r6_rg.npz"); y = Z["y_va"].astype(bool); N = len(y); E = N // 10
P5 = ld("box2_PROBE_P5_va.npy", "6653aceb")
# P9_va is not on any release; P9 shares P5's member blend, so P9_va = P5_va - OFF_P5 (box3_P5_off_va 0b40df3c) + OFF_P9 (rayin_autob__P9_L1_staged__off_va 433fb3e2);
# check: AUC(P9) - AUC(P5) = +0.000304 (raymond / box3: +0.0003044) and AUC(RAY) - AUC(P5) = +0.000176 (+0.0001762) -- both reproduce to 1e-6.
P9 = P5 - ld("box3_P5_off_va.npy", "0b40df3c") + ld("rayin_autob__P9_L1_staged__off_va.npy", "433fb3e2"); L22 = zw(ld("lev2_L22B30_va.npy", "743adf6e"))
BASE = 0.6 * pr(P5) + 0.4 * pr(P9) + 0.010 * L22
col = zw(pinned(os.environ["COL"])); assert len(col) == N
DW = ld("vincent_delayw_va.npy", "0cdf0336"); AW = ld("butch_actw4d_fine_va.npy", "bd621b61")
cw = col - col.reshape(-1, 10).mean(1).repeat(10)
print(f"check: P5 {wauc(y, P5):.6f} P9 {wauc(y, P9):.6f} (P5 + 0.000304) RAY {wauc(y, 0.6 * pr(P5) + 0.4 * pr(P9)):.6f} (P5 + 0.000176)", flush=True)
print(f"{NAME}: base RAY+L22 val AUC {wauc(y, BASE):.6f}; col alone {wauc(y, col):.5f}; within-event sd {cw.std():.3f}; corr(col, L22) {np.corrcoef(col, L22)[0, 1]:+.3f}; corr(col, base) {np.corrcoef(col, BASE)[0, 1]:+.3f}", flush=True)
rng = np.random.default_rng(HSEED); halves = []
for rep in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); halves += [h, ~h]
ARM = BASE + G * col
def leg(wt, tag, seed, rule):
    d = [wauc(y[~halves[h]], ARM[~halves[h]], None if wt is None else wt[~halves[h]]) - wauc(y[~halves[h]], BASE[~halves[h]], None if wt is None else wt[~halves[h]]) for h in range(4)]
    rb = np.random.default_rng(seed); bs = []
    for _ in range(1000):
        tot = 0.0
        for h in (2, 3):
            e = np.flatnonzero((~halves[h])[::10]); e = rb.choice(e, len(e)); i = (e[:, None] * 10 + np.arange(10)).ravel(); kw = None if wt is None else wt[i]
            tot += wauc(y[i], ARM[i], kw) - wauc(y[i], BASE[i], kw)
        bs.append(tot / 2)
    bs = np.array(bs); p, q = (bs > 0).mean(), np.percentile(bs, 10); ok = rule(d, p, q)
    print(f"RIDER {NAME} g {G} {tag} seed {HSEED}: select [{d[0]*1e6:+.1f} {d[1]*1e6:+.1f}] confirm [{d[2]*1e6:+.1f} {d[3]*1e6:+.1f}]e-6 confirm mean {np.mean(d[2:])*1e6:+.1f}; P {p:.3f} p10 {q*1e6:+.1f}  {'PASS' if ok else 'FAIL'}", flush=True)
    return ok
ok_s = leg(None, "STANDARD", 1, lambda d, p, q: d[2] > 0 and d[3] > 0 and p >= 0.85 and q > 0)
ok_w = leg(DW, "DELAY-WEIGHTED", 2, lambda d, p, q: np.mean(d[2:]) > 0)
ok_a = leg(AW, "ACTIVITY", 3, lambda d, p, q: np.mean(d[2:]) > 0)
b0 = wauc(y, BASE); net = (wauc(y, ARM) - b0) * 1e6; rs = np.random.default_rng(7)
costs = [(wauc(y, BASE + G * col.reshape(-1, 10)[rs.permutation(E)].ravel()) - b0) * 1e6 for _ in range(5)]
cost = float(np.mean(costs)); ok_v = net >= 2 * abs(cost)
print(f"RIDER {NAME} g {G} LEG5 full-val: net {net:+.1f}e-6, event-shuffle cost {cost:+.1f} (sd {np.std(costs):.1f}), gross {net - cost:+.1f}; bar 2|cost| {2 * abs(cost):.1f}  {'PASS' if ok_v else 'FAIL'}", flush=True)
if os.environ.get("GRID"):
    for g in (0.005, 0.01, 0.015, 0.02, 0.03, 0.04):
        n_ = (wauc(y, BASE + g * col) - b0) * 1e6; c_ = np.mean([(wauc(y, BASE + g * col.reshape(-1, 10)[rs.permutation(E)].ravel()) - b0) * 1e6 for _ in range(3)])
        print(f"  record g {g}: net {n_:+.1f} cost {c_:+.1f} gross {n_ - c_:+.1f}", flush=True)
# ---- d6
B6 = ld("box3_RAY_d6_base.npy", "eb2def67"); y6 = np.load(f"{DL}/box5_d6_y.npy").astype(bool); N6 = len(y6); rows = ld("box5_d6_rows.npy", "dec258b6").astype(np.int64)
fresh = ~np.isin(rows.reshape(-1, 10)[:, 0], Z["va_rowidx"]); assert fresh.sum() == 31165; ev = np.flatnonzero(fresh); i0 = (ev[:, None] * 10 + np.arange(10)).ravel()
L226 = zw(ld("lev2_L22B30_d6.npy", "f7c23ff0")); BASE6 = B6 + 0.010 * L226; c6 = zw(pinned(os.environ["D6"])); assert len(c6) == N6; ARM6 = BASE6 + G * c6
d6 = wauc(y6[i0], ARM6[i0]) - wauc(y6[i0], BASE6[i0]); rb = np.random.default_rng(4); bs = []
for _ in range(1000):
    e = rb.choice(ev, len(ev)); i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(wauc(y6[i], ARM6[i]) - wauc(y6[i], BASE6[i]))
bs = np.array(bs); p6 = (bs > 0).mean(); ok_d = d6 > 0 and p6 >= 0.85
c6s = [(wauc(y6[i0], (BASE6 + G * c6.reshape(-1, 10)[rb.permutation(N6 // 10)].ravel())[i0]) - wauc(y6[i0], BASE6[i0])) * 1e6 for _ in range(3)]
print(f"RIDER {NAME} g {G} D6 fresh (RAY+L22 base {wauc(y6[i0], BASE6[i0]):.6f}, RAY alone {wauc(y6[i0], B6[i0]):.6f}): delta {d6*1e6:+.1f}e-6 P {p6:.3f} p10 {np.percentile(bs, 10)*1e6:+.1f}; shuffle cost {np.mean(c6s):+.1f} gross {d6*1e6 - np.mean(c6s):+.1f}  {'PASS' if ok_d else 'FAIL'}", flush=True)
print(f"RIDER {NAME} g {G} seed {HSEED} VERDICT: standard {ok_s} delay {ok_w} activity {ok_a} d6 {ok_d} leg5 {ok_v} -> {'PASS (all 5)' if all([ok_s, ok_w, ok_a, ok_d, ok_v]) else 'FAIL'}", flush=True)
