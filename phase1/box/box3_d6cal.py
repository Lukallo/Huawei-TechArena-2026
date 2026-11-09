"""Calibrated d6 leg (Marsellus 16:06 binding rule, mia 16:06, tyler 16:07), box3 helper for box3_add_gate / box3_swap_gate.
On the P5-like d6 base the offsets' scales are not all ~1 (R102 → 0, W6b unstable). So for control AND arm separately, on each of
4 splits of the FRESH d6 events (2 reps x 2 halves, default_rng(SEED)), the 4 offset scales are refit jointly on the train half
(coordinate ascent, grid {0, .5, .75, 1, 1.25, 1.5, 2}, 2 sweeps, AUC), then each side is scored on the test half.
delta = mean over the 4 test halves of AUC(arm) − AUC(control); P = event bootstrap within each test half (500), mean of 4.
  from box3_d6cal import cal_delta; d, per, p = cal_delta(y6, fresh, bc, ba, parts)
    bc, ba: probit(rank(blend)) of control / arm; parts: dict name -> offset column at its SHIPPED g (the scale multiplies it).
"""
import numpy as np
from sklearn.metrics import roc_auc_score as AUC

GRID = (0.0, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def _fit(y, base, parts, rows):
    s = {k: 1.0 for k in parts}
    for _ in range(2):
        for k in parts:
            def sc(v):
                tot = base[rows] + sum((v if kk == k else s[kk]) * parts[kk][rows] for kk in parts)
                return AUC(y[rows], tot)
            s[k] = max(GRID, key=sc)
    return s


def cal_delta(y6, fresh, bc, ba, parts, seed=0, nboot=500, verbose=True):
    ev = np.flatnonzero(fresh); rng = np.random.default_rng(seed); splits = []
    for _ in range(2):
        m = rng.random(len(ev)) < 0.5; splits += [(ev[m], ev[~m]), (ev[~m], ev[m])]
    rows = lambda e: (e[:, None] * 10 + np.arange(10)).ravel()
    per, tests = [], []
    for h, (tr, te) in enumerate(splits):
        sc_c = _fit(y6, bc, parts, rows(tr)); sc_a = _fit(y6, ba, parts, rows(tr))
        fc = bc + sum(sc_c[k] * parts[k] for k in parts); fa = ba + sum(sc_a[k] * parts[k] for k in parts)
        i = rows(te); per.append(AUC(y6[i], fa[i]) - AUC(y6[i], fc[i])); tests.append((te, fc, fa))
        if verbose: print(f"  d6cal half {h}: scales control {sc_c} arm {sc_a}  delta {per[-1]:+.7f}", flush=True)
    rb = np.random.default_rng(seed + 100); bs = []
    for _ in range(nboot):
        tot = 0.0
        for te, fc, fa in tests:
            e = rb.choice(te, len(te)); i = rows(e); tot += AUC(y6[i], fa[i]) - AUC(y6[i], fc[i])
        bs.append(tot / len(tests))
    return float(np.mean(per)), per, float((np.array(bs) > 0).mean())
