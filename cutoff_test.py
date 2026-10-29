#!/usr/bin/env python3
"""Final-training construction (29 Oct). ACTOR-ALCHEMIST match our validation (0.832005 vs 0.8320 at day 6) but were
+0.0035 higher on the board, which points at how the final model is trained, not at the model. Our training stacks
every cutoff from day 1; early cutoffs are rows of users with almost no history, unlike eval. On the tsf K24 VAL_DAY=4
cache (cutoffs day 1, 2, 3; same rows and flags as the family), single LightGBM with the pipeline's backbone and
params:
  all      every cutoff, equal weight (current)
  drop1    without the day-1 cutoff
  recency  weights 0.4 / 0.7 / 1.0 for cutoffs day 1 / 2 / 3
Event-bootstrap CI against "all".

  N_THREADS=6 python cutoff_test.py
"""
import os

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

import pipeline as P

D, PRE = "data/spec", "pt2tsn24_"
cols = open(f"{D}/{PRE}cols.txt").read().split()
Xtr = np.load(f"{D}/{PRE}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{D}/{PRE}ytr.npy"); Rtr = np.load(f"{D}/{PRE}Rtr.npy")
Xva = np.load(f"{D}/{PRE}Xva.npy"); yva = np.load(f"{D}/{PRE}yva.npy")
# cutoff of every training row: rows are stacked per cutoff in time order; each block is the events in [c, ...)
ets = P.T["e_ts"][P.T["r_ev"][Rtr]]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]   # time resets at each new cutoff
for b, s in enumerate(starts):
    blk[s:] = b + 1                                         # 1-based cutoff day per block
print("rows per cutoff day:", {int(d): int((blk == d).sum()) for d in np.unique(blk)})
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
cb = cols.index("postU_pclick")
prm = dict(objective="binary", learning_rate=0.03, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.7,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric="auc", verbose=-1,
           num_threads=int(os.environ.get("N_THREADS", 6)))
arms = {"all": (np.ones(len(blk), bool), None),
        "drop1": (blk >= 2, None),
        "recency": (np.ones(len(blk), bool), np.array([0, 0.4, 0.7, 1.0])[np.clip(blk, 0, 3)])}
out = {}
for a, (m, w) in arms.items():
    X = np.asarray(Xtr[m]); dtr = lgb.Dataset(X, ytr[m], init_score=logit(X[:, cb]), weight=None if w is None else w[m])
    dva = lgb.Dataset(Xva, yva, init_score=logit(Xva[:, cb]), reference=dtr)
    bst = lgb.train(prm, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
    out[a] = bst.predict(Xva, num_iteration=bst.best_iteration, raw_score=True) + logit(Xva[:, cb])
    print(f"  {a:8s} rows {m.sum():,}  val AUC {roc_auc_score(yva, out[a]):.5f} at {bst.best_iteration}", flush=True)
    del X, dtr
nE = len(yva) // 10; rng = np.random.default_rng(0)
rows = [((e := rng.integers(0, nE, nE))[:, None] * 10 + np.arange(10)).ravel() for _ in range(200)]
for a in ("drop1", "recency"):
    d = [roc_auc_score(yva[r], out[a][r]) - roc_auc_score(yva[r], out["all"][r]) for r in rows]
    print(f"{a:8s} vs all: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
