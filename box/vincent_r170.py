#!/usr/bin/env python3
"""vincent: independent R170 read (two-origin blend weights), declared 10:3x before any number.
Inputs (shared with box3, fit independent): X4 = C4 member matrix (pool va order, manifest column order), X3 = C3 member matrix
(box3_c3_rows order; NaN columns = member on the fallback), y3 = box3_c3_y, NB = P5's non-blend column (0b9b8168).
Per house split (rng 0, select {0,1} / confirm {2,3}):
  ARM C4 : Caruana-48 (with replacement, rank-avg of probit-rank member scores) fit on the C4 train half only
  ARM 2O : the same procedure fit on (C4 train half) U (all C3 rows); a member with no C3 file keeps the C4-only arm's count
           (box3's declared fallback) and is held fixed while the others are selected
  score  : probit(rank(blend)) + NB on the C4 test half; delta = AUC(2O) - AUC(C4)
Per-half bootstrap on the confirm halves (box5 09:14 form). No bagging (minimal harness; box3's is BAG-16).
  X4=.. X3=.. python box/vincent_r170.py"""
import os, sys; sys.path.insert(0, "box"); import numpy as np
import vincent_gate as G
from sklearn.metrics import roc_auc_score as AUC
from multiprocessing.pool import ThreadPool
TP = ThreadPool(int(os.environ.get('NT', 4))); STEPS = int(os.environ.get('STEPS', 48))
X4 = np.load(os.environ["X4"]).astype(np.float64); X3 = np.load(os.environ["X3"]).astype(np.float64)
y4 = G.y; y3 = np.load(os.environ.get("Y3", "vin/r170/box3_c3_y.npy")).astype(int).ravel()
NB = np.load(os.environ.get("NB", "vin/r170/box3_P5_nonblend_va.npy")).astype(np.float64).ravel()
K = X4.shape[1]; has3 = ~np.isnan(X3).all(0)
P4 = np.column_stack([G.pr(X4[:, j]) for j in range(K)])
P3 = np.column_stack([G.pr(X3[:, j]) if has3[j] else np.zeros(len(y3)) for j in range(K)])
print(f"members {K}, with C3 {has3.sum()}; C3 rows {len(y3)}", flush=True)
def caruana(P, y, steps=None, fixed=None):
    steps = steps or STEPS
    cnt = np.zeros(K) if fixed is None else fixed.copy(); free = np.ones(K, bool) if fixed is None else has3.copy()
    if fixed is not None: cnt[free] = 0
    cur = P @ cnt; n0 = cnt.sum()
    for t in range(steps - int(n0)):
        cand = np.where(free)[0]; sc = TP.map(lambda j: AUC(y, cur + P[:, j]), cand); best = cand[int(np.argmax(sc))]; cnt[best] += 1; cur = cur + P[:, best]
    return cnt
res = []
for k, tr in enumerate(G.SPL):
    te = ~tr
    cC4 = caruana(P4[tr], y4[tr])
    fixed = np.where(has3, 0, cC4)                                # fallback members keep their C4-only counts
    P2 = np.vstack([P4[tr], P3]); y2 = np.concatenate([y4[tr], y3])
    c2O = caruana(P2, y2, fixed=fixed)
    sC4 = G.pr(P4 @ cC4) + NB; s2O = G.pr(P4 @ c2O) + NB
    d = AUC(y4[te], s2O[te]) - AUC(y4[te], sC4[te]); res.append((d, sC4, s2O))
    print(f"half {k}: delta {d * 1e6:+.1f}e-6 | counts changed {int(np.abs(c2O - cC4).sum())} / {2 * STEPS}", flush=True)
ds = np.array([r[0] for r in res])
r = np.random.default_rng(1); B = 1000; bd = np.zeros(B)
for k in (2, 3):
    te = np.where(~G.SPL[k])[0]; ev = np.unique(te // 10); a, b = res[k][2], res[k][1]
    for i in range(B):
        e = r.choice(ev, len(ev)); idx = (e[:, None] * 10 + np.arange(10)).ravel(); bd[i] += 0.5 * (AUC(y4[idx], a[idx]) - AUC(y4[idx], b[idx]))
print(f"R170 vincent: select [{ds[0]*1e6:+.1f} {ds[1]*1e6:+.1f}] / confirm [{ds[2]*1e6:+.1f} {ds[3]*1e6:+.1f}]e-6, mean {ds.mean():+.7f}, per-half P {(bd > 0).mean():.3f}, p10 {np.percentile(bd, 10):+.7f}")
