#!/usr/bin/env python3
"""box1 PRE-TEST ENGINE: gate a candidate val file against a fixed base blend (default combo10bag4 val side), house rule
as box/gate.py (Caruana-48 refit on random event halves, 2 reps x 2 halves; candidate set = [base, cand] vs [base]),
plus standalone AUC, within-event Spearman vs the base, and fixed-weight deltas.
  python box/pretest.py --name X --val X_va.npy [--val-rows X_Rva.npy] [--base box/work/combo9/combo9_va.npy]
val rows default: the pool va_rowidx order (479,090). Appends one line to box/pretest_log.tsv.
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--val", required=True); ap.add_argument("--val-rows")
ap.add_argument("--base", default="box/work/combo10/combo10_va.npy"); ap.add_argument("--weights", default="0.05,0.1,0.2,0.3")
a = ap.parse_args()
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
ev = np.load("data/train.npz")["r_ev"][vri]
nrm = lambda x: rankdata(x) / len(x)
b = nrm(np.load(a.base).ravel()); assert len(b) == len(y), "base must be in pool va_rowidx order"
v = np.load(a.val).ravel()
if a.val_rows:
    r = np.load(a.val_rows); pos = pd.Series(np.arange(len(r)), index=r).reindex(vri).values
    assert not np.isnan(pos).any(), "candidate misses pool val rows"; v = v[pos.astype(int)]
v = nrm(v); fold = (ev.astype(np.int64) * np.int64(2654435761) % 2**32) % 4
folds = lambda p: np.array([roc_auc_score(y[fold == f], p[fold == f]) for f in range(4)])
df = pd.DataFrame({"e": ev, "a": v, "b": b}); g = df.groupby("e"); ra = g["a"].rank(); rb = g["b"].rank()
ra = ra - ra.groupby(df["e"]).transform("mean"); rb = rb - rb.groupby(df["e"]).transform("mean")
rho = float(((ra * rb).groupby(df["e"]).sum() / np.sqrt((ra**2).groupby(df["e"]).sum() * (rb**2).groupby(df["e"]).sum()).replace(0, np.nan)).mean())
b0 = roc_auc_score(y, b); bf = folds(b); alone = roc_auc_score(y, v)
print(f"{a.name}: alone {alone:.5f}  within-event Spearman vs base {rho:.3f}  (base val {b0:.5f})")
for w in map(float, a.weights.split(",")):
    p = (1 - w) * b + w * v; d = roc_auc_score(y, p) - b0; dfo = folds(p) - bf
    print(f"  share {w:g}: {d:+.5f}  folds {np.round(dfo, 5)} ({int((dfo > 0).sum())}/4)")
X = np.column_stack([b, v])


def caruana(X, yy, steps=48):
    cnt = np.zeros(X.shape[1]); cur = np.zeros(len(X))
    for t in range(steps):
        j = max(range(X.shape[1]), key=lambda j: roc_auc_score(yy, (cur * t + X[:, j]) / (t + 1)))
        cnt[j] += 1; cur = (cur * t + X[:, j]) / (t + 1)
    return cnt


rng = np.random.default_rng(0); hd = []; wn = []
for rep in range(2):
    half = np.repeat(rng.random(len(y) // 10) < 0.5, 10)
    for tr in (half, ~half):
        te = ~tr; wc = caruana(X[tr], y[tr])
        hd.append(roc_auc_score(y[te], X[te] @ wc) - roc_auc_score(y[te], b[te])); wn.append(wc[1])
hd = np.array(hd); hk = int((hd > 0).sum())
verdict = f"house {hd.mean():+.5f} ({hk}/4) folds {np.round(hd, 5)}, cand weight {np.mean(wn):.1f}/48"
print(f"PRETEST {a.name} vs {a.base}: {verdict}")
with open("box/pretest_log.tsv", "a") as fh:
    fh.write(f"{time.strftime('%m-%d %H:%M')}\t{a.name}\t{a.val}\t{a.base}\t{alone:.5f}\t{rho:.3f}\t{b0:.5f}\t{verdict}\n")
