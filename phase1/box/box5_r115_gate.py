#!/usr/bin/env python3
"""R115 offset gate (box5) on the FIXED shipped P4 val side (box2_PROBE_P4_va.npy = 14a + 0.07 f24 + 0.02 R102 + r95clogit split; pool order).
Candidate c (pool val order): z = standardised probit(rank(c)); m = event mean of z, d = z - m. Staircase (Marsellus 23:33): m is replaced by
its residual on the event means of f24 / R102 / r95clogit (OLS with intercept, then re-standardised). Arms over REF = probit(rank(P4)):
  MEAN  REF + g m_res     DEMEAN  REF + g d     SPLIT  REF + g1 m_res + g2 d (g1, g2 picked jointly)
Honest: event halves (rng 0, 2 reps x 2 = 4), g on the train half from [0, GMAX] step GSTEP, delta on the test half vs REF.
Bootstrap (21:41 rule): full-val REF + median-g arm, 1000 event resamples: keep if all 4 halves > 0, P(>0) >= 0.85, p10 > 0.
(No per-half Caruana refit of P4's members: weights are the shipped full-val ones; see box5's R103 note.)
  python box/box5_r115_gate.py cand_va.npy [cand2_va.npy ...]
"""
import os
import sys

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

D = "../box5_dl/c13s/"
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); N = len(y); E = N // 10
BASEF = os.environ.get("BASE", D + "box2_PROBE_P4_va.npy"); REF = norm.ppf(rankdata(np.load(BASEF).ravel()) / (N + 1)); sd = REF.std()
zs = lambda c: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(np.asarray(c, np.float64).ravel()) / (N + 1)))
emean = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
S = np.column_stack([np.ones(N)] + [emean(zs(np.load(f))) for f in (D + "fm_f24_va.npy", D + "box3_r102_va.npy", "box/work/box5_r95/box5_r95clogit_va.npy")])
GRID = np.round(np.arange(0, float(os.environ.get("GMAX", 0.2)) + 1e-9, float(os.environ.get("GSTEP", 0.01))), 4)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
rb = np.random.default_rng(1); BS = [rb.choice(E, E) for _ in range(1000)]
print(f"REF {BASEF} AUC {AUC(y, REF):.5f}", flush=True); ARMSEL = os.environ.get("ARMS", "MEAN,DEMEAN,SPLIT").split(",")
cap = lambda v: np.clip(v, -3 * sd, 3 * sd)
FORM = os.environ.get("FORM", "rank")   # rank: std probit(rank(c)); raw: c standardised, clipped +-5 sd (R117: keeps the calibration)
def zraw(c):
    c = np.asarray(c, np.float64).ravel(); c = (c - c.mean()) / c.std(); return np.clip(c, -5, 5)
for f in sys.argv[1:]:
    z = zs(np.load(f)) if FORM == "rank" else zraw(np.load(f)); m = emean(z); d = z - m
    beta = np.linalg.lstsq(S, m, rcond=None)[0]; mr = m - S @ beta; mr = mr / mr.std(); r2 = 1 - mr.var() * 0 - ((m - S @ beta).var() / m.var())
    arms = {"MEAN": lambda g: REF + cap(g[0] * mr), "DEMEAN": lambda g: REF + cap(g[0] * d), "SPLIT": lambda g: REF + cap(g[0] * mr + g[1] * d)}
    for a, fn in arms.items():
        if a not in ARMSEL:
            continue
        cands = [(g,) for g in GRID] if a != "SPLIT" else [(g1, g2) for g1 in GRID[::2] for g2 in GRID[::2]]
        dl, gs = [], []
        for tr in splits:
            te = ~tr; g = max(cands, key=lambda g: AUC(y[tr], fn(g)[tr])); gs.append(g); dl.append(AUC(y[te], fn(g)[te]) - AUC(y[te], REF[te]))
        dl = np.array(dl); gm = tuple(np.median(np.array(gs), 0)); s = fn(gm); bs = []
        for e in BS:
            i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y[i], s[i]) - AUC(y[i], REF[i]))
        bs = np.array(bs); p, q10 = (bs > 0).mean(), np.percentile(bs, 10)
        ok = (dl > 0).all() and p >= 0.85 and q10 > 0
        print(f"{os.path.basename(f):32s} [{FORM}] {a:6s} (event-mean R2 on f24/R102/r95 {r2:.3f}): honest {dl.mean():+.6f} folds {np.round(dl * 1e6).astype(int).tolist()}e-6 "
              f"({int((dl > 0).sum())}/4), g -> {tuple(round(x, 3) for x in gm)}; bootstrap P(>0) {p:.2f}, p10 {q10:+.6f}{'  KEEP' if ok else ''}", flush=True)
