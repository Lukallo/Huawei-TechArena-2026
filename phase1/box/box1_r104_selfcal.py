#!/usr/bin/env python3
"""box1 R104(1) blend self-calibration (Marsellus 22:25, DeepSeek round 11), on a combo's val side (pool va_rowidx order).
z = probit(rank(blend)); zbar_e = event mean of z. On the TRAIN half of the house folds (gate.py halves: rng 0, 2 reps x 2), fit an
isotonic map zbar -> event has-click p_e, turn it into the zbar scale with probit, and remove its linear part (fit a + b*zbar on the
same train events): the offset is the NONLINEAR calibration residual, d_e = probit(iso(zbar_e)) - (a + b*zbar_e), added to every row
of the event as g * d_e. g picked on the train half (grid, maximising pooled AUC), applied to the test half. Report per-fold test
deltas, the stitched rep-0 file's event bootstrap P(delta > 0), and corr(d_e, f24 event mean).
  python box/box1_r104_selfcal.py <combo_va.npy> [fm_f24_va.npy]
"""
import sys
import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score

Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
ev = np.load("data/train.npz")["r_ev"][vri]; n = len(y)
assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all()
s = np.load(sys.argv[1]).ravel().astype(float); assert len(s) == n
z = ndtri(rankdata(s) / (n + 1)); zb = z.reshape(-1, 10).mean(1); hc = y.reshape(-1, 10).max(1); E = len(zb)
G = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]


def offset(tr):
    iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(zb[tr], hc[tr])
    r = ndtri(np.clip(iso.predict(zb), 1e-4, 1 - 1e-4))
    A = np.c_[np.ones(tr.sum()), zb[tr]]; ab = np.linalg.lstsq(A, r[tr], rcond=None)[0]
    return r - (ab[0] + ab[1] * zb)


rng = np.random.default_rng(0); res = []; out = np.zeros(n); dfull = None
for rep in range(2):
    half = rng.random(E) < 0.5
    for tr in (half, ~half):
        te = ~tr; d = offset(tr); rows_tr = np.repeat(tr, 10); rows_te = np.repeat(te, 10); dr = np.repeat(d, 10)
        base_tr = roc_auc_score(y[rows_tr], z[rows_tr])
        aucs = [roc_auc_score(y[rows_tr], z[rows_tr] + g * dr[rows_tr]) for g in G]; g = G[int(np.argmax(aucs))]
        dt = roc_auc_score(y[rows_te], z[rows_te] + g * dr[rows_te]) - roc_auc_score(y[rows_te], z[rows_te])
        res.append((g, dt, max(aucs) - base_tr))
        if rep == 0:
            out[rows_te] = (z + g * dr)[rows_te]
        if dfull is None:
            dfull = d
        print(f"rep {rep}: g {g} (train gain {max(aucs) - base_tr:+.6f}) -> test delta {dt:+.6f}", flush=True)
gs = np.array([r[0] for r in res]); dts = np.array([r[1] for r in res])
print(f"R104(1) self-calibration: mean test delta {dts.mean():+.6f} ({int((dts > 0).sum())}/4 > 0), g {gs.tolist()} ({int((gs > 0).sum())}/4 > 0)")
# event bootstrap of the stitched rep-0 file vs z
from scipy.stats import rankdata as rk
def wauc(sc, w):
    o = np.argsort(sc, kind="mergesort"); u, inv = np.unique(sc[o], return_inverse=True)
    wp = np.bincount(inv, w[o] * y[o]); wn = np.bincount(inv, w[o] * (1 - y[o])); cn = np.cumsum(wn) - wn
    return float(((cn + 0.5 * wn) * wp).sum() / (wp.sum() * wn.sum()))
g_ = np.random.default_rng(1); ds = []
for b in range(500):
    c = np.bincount(g_.integers(0, E, E), minlength=E).astype(float); w = np.repeat(c, 10)
    ds.append(wauc(out, w) - wauc(z, w))
ds = np.array(ds)
print(f"bootstrap (stitched rep 0, B 500): mean {ds.mean():+.6f}, P(delta > 0) {(ds > 0).mean():.3f}, 10th pct {np.percentile(ds, 10):+.6f}")
if len(sys.argv) > 2:
    f = np.load(sys.argv[2]).ravel().astype(float); fz = ndtri(rankdata(f) / (n + 1)).reshape(-1, 10).mean(1)
    print(f"corr(event offset d_e, f24 event mean) = {np.corrcoef(dfull, fz)[0, 1]:+.3f}")
