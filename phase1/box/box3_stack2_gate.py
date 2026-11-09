#!/usr/bin/env python3
"""GIVEN-SRS10c gate on the STACK-2 VAL base (Marsellus 20:43: lever-R4 R4-1 CHOICE-SRS / R4-2 HEAVY-LABEL SRS; box3 runs the reads).
Pre-registered by box3 before any read of an R4 column.
STACK-2 = raymond_add_col(gated B, SRS10c, 0.015). Its val side (the gated swap moves eval rows only, so B's val side is the shipped one):
  BASE = pr(0.25·pr(P5) + 1.25·pr(P11c) − 0.5·pr(P10)) + 0.79·0.015·zS(SRS10c_va 0c3f0694)    (zS = raymond_add_col transform, val constants)
Arms (new column zN with the same transform):
  ADD  (primary, 'given SRS10c'):  BASE + 0.79·g·zN
  SWAP (secondary):                 BASE − 0.79·0.015·zS + 0.79·g·zN
g by 8-fold event CV (rng 0): fit on the 7 other folds over GRID 0..0.05 step 0.0025, read on the held-out fold.
PASS (Marsellus 20:43 bar): mean held-out delta >= +50e-6 AND >= 7/8 folds > 0. Also recorded: delay / activity weighted deltas at the
CV-median g, fixed-g reads at 0.015, corr(new, SRS10c), and a within-event shuffle cost of the change (leg-5 style).
  COL=<va.npy>@<md5> python box/box3_stack2_gate.py
"""
import hashlib, os
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
md5 = lambda p: hashlib.md5(open(p, "rb").read()).hexdigest()[:8]
def ldp(p, m): assert md5(p) == m, f"md5 {p} {md5(p)} != {m}"; return np.load(p).astype(np.float64).ravel()
pr = lambda x: norm.ppf((rankdata(x) - 0.5) / len(x))
def ztf(va):
    lo, hi = np.percentile(va, [0.1, 99.9]); v = np.clip(va, lo, hi); return (v - v.mean()) / v.std()
Zp = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Zp["y_va"].astype(int); N = len(y); E = N // 10
P5 = ldp("box/work/box3/probe_p5/box2_PROBE_P5_va.npy", "6653aceb")
P11c = ldp("box/work/autob/P11c_L11_c125/out/P11c_L11_c125_va.npy", "9ca078c8")
P10 = ldp("box/work/autob/P10_rebuild_1815/out/P10_rebuild_1815_va.npy", "b2e1b000")
zS = ztf(ldp("box/work/srs10c/x/data/r8/d6/lev3/lev3_SRS10c_va.npy", "0c3f0694"))
PB = pr(0.25 * pr(P5) + 1.25 * pr(P11c) - 0.5 * pr(P10)); BASE = PB + 0.79 * 0.015 * zS
p, m = os.environ["COL"].split("@"); zN = ztf(ldp(p, m)); assert len(zN) == N
print(f"pr(B) val AUC {AUC(y, PB):.6f} | STACK-2 val base AUC {AUC(y, BASE):.6f} | corr(new, SRS10c) {np.corrcoef(zN, zS)[0,1]:.4f}", flush=True)
WD = ldp("box/work/r170/vincent_delayw_va.npy", "0cdf0336"); WA = ldp("box/work/r170/actw/butch_actw4d_fine_va.npy", "bd621b61")
GRID = np.round(np.arange(0.0, 0.05001, 0.0025), 4)
fold = np.random.default_rng(0).integers(0, 8, E); rows = lambda ev: (ev[:, None] * 10 + np.arange(10)).ravel()
ARMS = {"ADD": BASE, "SWAP": BASE - 0.79 * 0.015 * zS}
for arm, A0 in ARMS.items():
    dl, gs = [], []
    for f in range(8):
        tr, te = rows(np.flatnonzero(fold != f)), rows(np.flatnonzero(fold == f)); b_tr = AUC(y[tr], BASE[tr])
        g = max(GRID, key=lambda g: AUC(y[tr], A0[tr] + 0.79 * g * zN[tr]) - b_tr)
        dl.append(AUC(y[te], A0[te] + 0.79 * g * zN[te]) - AUC(y[te], BASE[te])); gs.append(float(g))
    gm = float(np.median(gs)); S = A0 + 0.79 * gm * zN
    leg = {t: AUC(y, S, sample_weight=w) - AUC(y, BASE, sample_weight=w) for t, w in (("std", None), ("delay", WD), ("activity", WA))}
    fx = AUC(y, A0 + 0.79 * 0.015 * zN) - AUC(y, BASE)
    perm = (np.argsort(np.random.default_rng(3).random((E, 10)), 1) + (np.arange(E) * 10)[:, None]).ravel()
    cost = AUC(y, BASE) - AUC(y, BASE + (S - BASE)[perm])
    dm = float(np.mean(dl)); npos = sum(d > 0 for d in dl); ok = dm >= 50e-6 and npos >= 7
    print(f"{arm}: 8-fold CV held-out mean {dm*1e6:+.1f}e-6, folds [{' '.join(f'{d*1e6:+.0f}' for d in dl)}] {npos}/8 > 0, g per fold {gs} | "
          f"at median g {gm}: std {leg['std']*1e6:+.1f} delay {leg['delay']*1e6:+.1f} activity {leg['activity']*1e6:+.1f}e-6, "
          f"shuffle cost {cost*1e6:+.1f}e-6 | fixed g 0.015: {fx*1e6:+.1f}e-6 | VERDICT {'PASS' if ok else 'FAIL'}", flush=True)
