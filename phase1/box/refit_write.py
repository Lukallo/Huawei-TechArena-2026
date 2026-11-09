#!/usr/bin/env python3
"""Caruana-refit blend of r6_rg pool + box kept families (as Adarsh's team greedy / the house rule), vs the fixed-weight
blend gate.py write uses. Prints held-out numbers (refit on one event half, scored on the other, 2 reps x 2 halves) and,
with --out, writes a CSV whose weights are refit on all of val (rowid order of submission_r6_rg.csv).
  python box/refit_write.py [--out box_X_refit.csv] [--steps 48]
"""
import argparse
import importlib.util
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser(); ap.add_argument("--out"); ap.add_argument("--steps", type=int, default=48)
ap.add_argument("--kept", help="alternative kept.json (e.g. a frozen snapshot in box/final/)")
a = ap.parse_args()
sys.argv = ["gate.py", "show"]
spec = importlib.util.spec_from_file_location("G", "box/gate.py"); G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)                                             # runs "show" (prints the fixed-weight blend)
if a.kept:
    import json as _j; G.kept = _j.load(open(a.kept))
Sva = G.pool("va"); names = list(Sva); X = np.column_stack([Sva[n][0] for n in names]); y = G.y
wfix = np.array([Sva[n][1] for n in names], float)


def caruana(X, yy, steps):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt


rng = np.random.default_rng(0); d = []
for rep in range(2):
    half = np.repeat(rng.random(len(y) // 10) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr; w = caruana(X[tr], y[tr], a.steps)
        d.append(roc_auc_score(y[te], X[te] @ w) - roc_auc_score(y[te], X[te] @ wfix))
d = np.array(d)
print(f"held-out refit vs fixed-weight blend: {d.mean():+.5f} folds {np.round(d, 5)} ({int((d > 0).sum())}/4 > 0)")
w = caruana(X, y, a.steps)
print("refit weights (/%d):" % a.steps, {n: int(c) for n, c in zip(names, w) if c})
print(f"in-sample val: refit {roc_auc_score(y, X @ w):.5f}, fixed {roc_auc_score(y, X @ wfix):.5f}")
if a.out:
    Sev = G.pool("ev"); E = np.column_stack([Sev[n][0] for n in names]); p = G.nrm(E @ w)
    ref = pd.read_csv(f"{G.P}/submission_r6_rg.csv"); assert np.array_equal(ref["rowid"].values, G.erid)
    pd.DataFrame({"rowid": G.erid, "predicted_probability": np.round(p, 7)}).to_csv(a.out, index=False)
    print(f"wrote {a.out}: {len(p):,} rows, rank corr vs r6_rg {np.corrcoef(G.rankdata(ref['predicted_probability']), p)[0, 1]:.4f}")
