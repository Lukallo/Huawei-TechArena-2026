#!/usr/bin/env python3
"""osprey R63 ship-risk audit: event-level bootstrap of AUC(B) - AUC(A) on the pool val rows, plus random event subsets of
~30 % / ~70 % (public / private-like split sizes, sampled without replacement), B replicates each.
AUC per replicate = weighted Mann-Whitney with event multiplicities as weights (one sort per model, then cumsums; ties = 1/2),
checked against sklearn on the full set.
  python box/osprey_r63_shiprisk.py A_va.npy B_va.npy [C_va.npy ...]   (all in pool va_rowidx order; pairs are (A,B), (B,C), ...)
Caveat: combo val sides are IN-SAMPLE (their blend weights were fit on these rows), so deltas lean optimistic; the honest nested
deltas are box2_combo.py's.
"""
import sys

import numpy as np
from sklearn.metrics import roc_auc_score

NB = 2000
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); n = len(y); ne = n // 10
ev = np.repeat(np.arange(ne), 10)
files = sys.argv[1:]; S = [np.load(f).ravel().astype(np.float64) for f in files]
assert all(len(s) == n for s in S)


def prep(s):
    o = np.argsort(s, kind="mergesort"); ss = s[o]
    grp = np.r_[0, np.cumsum(ss[1:] != ss[:-1])]                       # tie groups in sorted order
    return o, grp


P = [prep(s) for s in S]


def wauc(p, wrow):
    o, grp = p; w = wrow[o]; yy = y[o]
    wn = w * (1 - yy); wp = w * yy
    gn = np.bincount(grp, wn); gp = np.bincount(grp, wp)                # per tie group
    below = np.cumsum(gn) - gn                                          # negatives strictly below each group
    return float((gp * (below + 0.5 * gn)).sum() / (wp.sum() * wn.sum()))


one = np.ones(n)
for f, s, p in zip(files, S, P):
    a, b = wauc(p, one), roc_auc_score(y, s); assert abs(a - b) < 1e-9, (a, b)
    print(f"{f}: val AUC {a:.5f}")
rng = np.random.default_rng(63)
for i in range(len(files) - 1):
    A, B = P[i], P[i + 1]; full = wauc(B, one) - wauc(A, one)
    print(f"\n== {files[i + 1]} - {files[i]}: full-val delta {full:+.5f}")
    for lab, frac in (("bootstrap (all events, with replacement)", None), ("random 30% of events", 0.3), ("random 70% of events", 0.7)):
        d = np.empty(NB)
        for b in range(NB):
            if frac is None:
                we = np.bincount(rng.integers(0, ne, ne), minlength=ne).astype(float)
            else:
                we = np.zeros(ne); we[rng.choice(ne, int(frac * ne), replace=False)] = 1.0
            wr = we[ev]; d[b] = wauc(B, wr) - wauc(A, wr)
        q = np.percentile(d, [2.5, 50, 97.5])
        print(f"  {lab:42s} mean {d.mean():+.5f}  SD {d.std():.5f}  P(delta > 0) {(d > 0).mean():.3f}  95% [{q[0]:+.5f}, {q[2]:+.5f}]")
print("R63_DONE")
