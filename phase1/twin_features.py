#!/usr/bin/env python3
"""Twin-vs-real for every single-feature "model" (docs/PROBE_TRANSFORMER.md section 8).

Each of the pipeline's 141 validation features is a small model built on one idea (popularity, repeats, recency, SVD
taste, MF, ...). If the twin is faithful, every feature scores about the same on real and twin data. A feature that
does clearly better on REAL data points at structure the real generator has and our model of it lacks.

Compares the real VAL_DAY=4 cache (data/ovn_*) with one twin's cache, feature by feature: global AUC and within-event
AUC (clicked events only; both directions allowed, so the AUC is reported as max(a, 1 - a) with its sign). The real
LightGBM vs twin LightGBM difference is the overall offset; features are ranked by their difference minus that offset.

  python twin_features.py data/twin_b8
"""
import sys

import numpy as np
from sklearn.metrics import roc_auc_score


def load(d):
    cols = open(f"{d}/ovn_cols.txt").read().split()
    return cols, np.load(f"{d}/ovn_Xva.npy", mmap_mode="r"), np.load(f"{d}/ovn_yva.npy"), np.load(f"{d}/ovn_pva_lgb.npy")


def within(s, Y, has):
    S = s.reshape(-1, 10)[has]; sc = S[Y[has] == 1][:, None]
    return float(((sc > S) + 0.5 * (sc == S)).sum(1).mean() / 9 - 1 / 18)


def scores(cols, X, y, p):
    Y = y.reshape(-1, 10); has = Y.max(1) == 1; out = {}
    for j, c in enumerate(cols):
        s = np.nan_to_num(np.asarray(X[:, j], dtype=np.float64))
        if np.ptp(s) == 0:
            continue
        out[c] = (roc_auc_score(y, s), within(s, Y, has))
    out["LightGBM"] = (roc_auc_score(y, p), within(p, Y, has))
    return out


cr, Xr, yr, pr = load("data"); ct, Xt, yt, pt = load(sys.argv[1])
assert cr == ct, "real and twin caches have different feature lists"
R = scores(cr, Xr, yr, pr); Tw = scores(ct, Xt, yt, pt)
off_g = R["LightGBM"][0] - Tw["LightGBM"][0]; off_w = R["LightGBM"][1] - Tw["LightGBM"][1]
print(f"real minus twin, LightGBM: global {off_g:+.4f}, within {off_w:+.4f} (the overall offset)\n")
rows = []
for c in R:
    if c in Tw:
        g = abs(R[c][0] - 0.5) - abs(Tw[c][0] - 0.5); w = abs(R[c][1] - 0.5) - abs(Tw[c][1] - 0.5)
        rows.append((g - off_g, w - off_w, c, R[c], Tw[c]))
print(f"{'feature':24s} {'real glob':>9s} {'twin glob':>9s} {'excess':>7s}   {'real wthn':>9s} {'twin wthn':>9s} {'excess':>7s}")
for gx, wx, c, r, t in sorted(rows, key=lambda z: -max(z[0], z[1])):
    print(f"{c:24s} {r[0]:9.4f} {t[0]:9.4f} {gx:+7.4f}   {r[1]:9.4f} {t[1]:9.4f} {wx:+7.4f}")
