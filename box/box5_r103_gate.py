#!/usr/bin/env python3
"""R103 offset gate (box5), box2_offsets.py-style on a FIXED base val side (no per-half Caruana refit; the base's weights are full-val):
REF = probit(rank(BASE)) where BASE = box2_combo14a_va.npy (combo13s + R84s4, L33 bag-16, already + 0.07 f24), pool val order.
NEW column z standardised over val. Arms: ADD = REF + g z; DEMEAN = REF + g (z - event mean z) (row-level columns only).
Honest: event halves (rng 0, 2 reps x 2 = 4 halves as box2), g picked on the train half from [0, 0.14] step 0.01, scored on the test half
vs REF. Gate (Marsellus 21:41): 1000 event-bootstrap resamples of val at the median g: keep if mean > 0, all folds > 0, P(>0) >= 0.85,
p10 > 0. Rule 2 cap: g z clipped to +-3 sd of REF.
  python box/box5_r103_gate.py BASE_va.npy col1_va.npy [col2_va.npy ...]
"""
import os
import sys

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC

base, cols = sys.argv[1], sys.argv[2:]
y = np.load("adx/pool_rg/pool_r6_rg.npz")["y_va"].astype(int); N = len(y); E = N // 10
B = np.load(base).astype(np.float64).ravel(); assert len(B) == N
REF = norm.ppf(rankdata(B) / (N + 1)); sd = REF.std()
GRID = np.round(np.arange(0, float(os.environ.get("GMAX", 0.14)) + 1e-9, float(os.environ.get("GSTEP", 0.01))), 5)
rng = np.random.default_rng(0); splits = []
for _ in range(2):
    h = np.repeat(rng.random(E) < 0.5, 10); splits += [h, ~h]
rb = np.random.default_rng(1); BS = [rb.choice(E, E) for _ in range(1000)]
print(f"base {base}: AUC {AUC(y, REF):.5f}", flush=True)
for f in cols:
    z = np.load(f).astype(np.float64).ravel(); assert len(z) == N; z = (z - z.mean()) / z.std()
    zm = np.repeat(z.reshape(-1, 10).mean(1), 10); event_level = np.allclose(z, zm)
    arms = {"ADD": z} if event_level else {"ADD": z, "DEMEAN": z - zm}
    for a, v in arms.items():
        fn = lambda g: REF + np.clip(g * v, -3 * sd, 3 * sd)
        d, gs = [], []
        for tr in splits:
            te = ~tr; g = max(GRID, key=lambda g: AUC(y[tr], fn(g)[tr])); gs.append(float(g)); d.append(AUC(y[te], fn(g)[te]) - AUC(y[te], REF[te]))
        d = np.array(d); gm = float(np.median(gs)); s = fn(gm); bs = []
        for e in BS:
            i = (e[:, None] * 10 + np.arange(10)).ravel(); bs.append(AUC(y[i], s[i]) - AUC(y[i], REF[i]))
        bs = np.array(bs); p, q10 = (bs > 0).mean(), np.percentile(bs, 10)
        ok = d.mean() > 0 and (d > 0).all() and p >= 0.85 and q10 > 0
        print(f"{os.path.basename(f):22s} {a:6s}{' (event-level)' if event_level else ''}: honest {d.mean():+.6f} folds {np.round(d * 1e6).astype(int).tolist()}e-6 "
              f"({int((d > 0).sum())}/4), g {gs} -> {gm}; full-val at g {AUC(y, s) - AUC(y, REF):+.6f}; bootstrap P(>0) {p:.2f}, p10 {q10:+.6f}"
              f"{'  KEEP' if ok else ''}", flush=True)
