#!/usr/bin/env python3
"""R135 (box5): SWAP gate, P4's 2-seed rank-form r95 split offset vs the same offset from the 6-seed rank bag, on the P2 base
(box2_PROBE_P2_va = 14a + 0.07 f24 + 0.02 R102; P4 = P2 + g1 m + g2 (z - m) of the 2-seed r95, g (0.147, 0.059)).
z = std probit(rank(c)) over val, m = event mean. For each form, (g1, g2) refit on each train half (4 house halves, rng 0) on a grid,
scored on the test half; report each form's test AUCs, the paired 6s - 2s difference, and a 1000-event bootstrap of the difference at
each form's median g's (keep 6s if mean >= +0.00001, 4/4, P >= 0.85).
  python box/box5_r135_swap.py OLD_va.npy NEW_va.npy
"""
import sys
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); N = len(y); E = N // 10
REF = norm.ppf(rankdata(np.load("../box5_dl/c13s/box2_PROBE_P2_va.npy").ravel()) / (N + 1))
zs = lambda c: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(np.asarray(c, np.float64).ravel()) / (N + 1)))
em = lambda v: np.repeat(v.reshape(-1, 10).mean(1), 10)
G1 = np.round(np.arange(0, 0.301, 0.01), 3); G2 = np.round(np.arange(0, 0.121, 0.01), 3)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
forms = {}
for nm, f in (("2s", sys.argv[1]), ("6s", sys.argv[2])):
    z = zs(np.load(f)); m = em(z); d = z - m; res, gs = [], []
    for tr in splits:
        te = ~tr; yt = y[tr]; Rt, mt, dt = REF[tr], m[tr], d[tr]
        best = max(((a, b) for a in G1 for b in G2), key=lambda g: AUC(yt, Rt + g[0] * mt + g[1] * dt))
        gs.append(best); res.append(AUC(y[te], REF[te] + best[0] * m[te] + best[1] * d[te]))
    gm = tuple(np.median(np.array(gs), 0)); forms[nm] = (np.array(res), gm, REF + gm[0] * m + gm[1] * d)
    print(f"{nm}: test AUCs {np.round(res, 5).tolist()}, g per half {gs}, median g {gm}; full-val at median g {AUC(y, forms[nm][2]):.5f}", flush=True)
dd = forms["6s"][0] - forms["2s"][0]
rb = np.random.default_rng(1); bs = []
for _ in range(1000):
    e = rb.choice(E, E); i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y[i], forms["6s"][2][i]) - AUC(y[i], forms["2s"][2][i]))
bs = np.array(bs); p, q10 = (bs > 0).mean(), np.percentile(bs, 10)
ok = dd.mean() >= 1e-5 and (dd > 0).all() and p >= 0.85
print(f"SWAP 6s - 2s: honest {dd.mean():+.6f} folds {np.round(dd * 1e6).astype(int).tolist()}e-6 ({int((dd > 0).sum())}/4); bootstrap P(>0) {p:.2f}, p10 {q10:+.6f}"
      f"{'  KEEP 6s' if ok else ''}", flush=True)
