#!/usr/bin/env python3
"""Fable H4 risk check: is the cross-event level off for delays beyond what training covers?
VAL_DAY=2 K14 tsf cache (data/vd2k14, pipeline.py val): one training cutoff (day 1, target delays < 24 h), targets =
each user's first event in [day 2, day 7), delays to 120 h. Per delay cohort c, fit
    logit p = th0 + th1*z + sum_c (alpha_c + a_c*z) 1[c]     (reference cohort: delay < 24 h, the trained range)
with z = probit(rank(LightGBM)) as the base (round-12 rule: never a logit over an in-sample isotonic). SEs are
cluster-robust by event. The global-AUC value of the correction is cross-fitted 2-fold by event, 200-draw event
bootstrap. Leak: val labels only as the outcome, cross-fitted. Run from the repo root.
  python r6b_h4_delay.py [DIR PRE]
"""
import sys

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC

D = sys.argv[1] if len(sys.argv) > 1 else "data/vd2k14"
PRE = sys.argv[2] if len(sys.argv) > 2 else "pt2d2k14_"
cols = open(f"{D}/{PRE}cols.txt").read().split()
X = np.load(f"{D}/{PRE}Xva.npy", mmap_mode="r")
y = np.load(f"{D}/{PRE}yva.npy").astype(np.float64)
p = np.load(f"{D}/{PRE}pva_lgb.npy").astype(np.float64)
R = np.load(f"{D}/{PRE}Rva.npy")
T = np.load("data/train.npz")
ev = T["r_ev"][R]
assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "rows are not grouped by event"
delay = np.asarray(X[:, cols.index("hrs_since_cut")], np.float64)
n = len(y); nE = n // 10
z = ndtri((rankdata(p) - 0.5) / n)
EDGES = [24, 48, 72, 96]
NAMES = ["0-24", "24-48", "48-72", "72-96", "96-120"]
coh = np.searchsorted(EDGES, delay, side="right")
print(f"rows {n:,} events {nE:,}; LightGBM global {AUC(y, p):.5f}")
for c, nm in enumerate(NAMES):
    m = coh == c
    e = m[::10]
    print(f"  delay {nm:7s} h: events {e.sum():6,} ({e.mean():5.1%})  has-click {y[m].reshape(-1, 10).max(1).mean():.4f}"
          f"  mean p {p[m].mean():.4f}  sum-p/event {p[m].reshape(-1, 10).sum(1).mean():.4f}"
          f"  within-ev AUC {np.mean([AUC(a, b) for a, b in zip(y[m].reshape(-1, 10), p[m].reshape(-1, 10)) if 0 < a.sum() < 10]):.4f}")


def fit(Dm, yy, iters=30):
    th = np.zeros(Dm.shape[1])
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(Dm @ th)))
        H = (Dm * (q * (1 - q))[:, None]).T @ Dm
        st = np.linalg.solve(H + 1e-8 * np.eye(len(th)), Dm.T @ (yy - q)); th += st
        if np.abs(st).max() < 1e-9:
            break
    return th, H


def design(z, coh, cs, slope=True):
    cols_ = [np.ones_like(z), z]
    for c in cs:
        cols_.append((coh == c).astype(np.float64))
        if slope:
            cols_.append((coh == c) * z)
    return np.stack(cols_, 1)


def cluster_se(Dm, yy, th, H):
    q = 1 / (1 + np.exp(-(Dm @ th)))
    s = (Dm * (yy - q)[:, None]).reshape(nE, 10, -1).sum(1)   # per-event score
    Hi = np.linalg.inv(H)
    return np.sqrt(np.diag(Hi @ (s.T @ s) @ Hi))


fold = (np.arange(nE) * 2654435761 % 1000003 % 2).repeat(10)
rng = np.random.default_rng(0)
W = [np.bincount(rng.integers(0, nE, nE), minlength=nE).repeat(10) for _ in range(200)]
g0 = AUC(y, z); g0b = np.array([AUC(y, z, sample_weight=w) for w in W])

for label, cs, slope in [("shift 72+ (72-96, 96-120)", [3, 4], False),
                         ("affine 72-96, 96-120", [3, 4], True),
                         ("affine all cohorts vs 0-24", [1, 2, 3, 4], True),
                         ("shift all cohorts vs 0-24", [1, 2, 3, 4], False)]:
    Dm = design(z, coh, cs, slope)
    th, H = fit(Dm, y); se = cluster_se(Dm, y, th, H)
    names = ["th0", "th1"] + [f"{a}_{NAMES[c]}" for c in cs for a in (("alpha", "a") if slope else ("alpha",))]
    zz = np.empty(n)
    for f in (0, 1):
        t_, _ = fit(Dm[fold != f], y[fold != f]); zz[fold == f] = Dm[fold == f] @ t_
    d = np.array([AUC(y, zz, sample_weight=w) for w in W]) - g0b
    print(f"\n{label}: cross-fit dGlobal {AUC(y, zz) - g0:+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
    for nm, v, s in zip(names, th, se):
        print(f"   {nm:16s} {v:+.4f}  SE {s:.4f}  t {v / s:+.1f}")
    if not slope:
        for nm, v, s in zip(names[2:], th[2:], se[2:]):
            print(f"   -> {nm}: shift in z (probit-rank) units = alpha/th1 = {v / th[1]:+.4f} (SE {s / th[1]:.4f})")
