#!/usr/bin/env python3
"""Within-slate ranking GBDT (LightGBM lambdarank) on a pipeline feature cache, turned into click probabilities with the
bag's per-slate P(any click): p_i = P(click in slate) * softmax(s)_i. A different objective from the binary bag, for blends.

  CACHE_PRE=s4lw_ python rankgbdt.py val     # trains on {PRE}Xtr, scores {PRE}Xva, reports AUC alone and with the bag

Result (s4lw_ cache, VAL_DAY=4, bag 0.81056, within-slate bag 0.80731), negative:
  lambdarank   32 rounds, within-slate 0.80708, alone 0.80278, bag + 0.20 -> 0.81049
  rank_xendcg  107 rounds, within-slate 0.80756, alone 0.80506, bag + 0.20 -> 0.81060 (+0.00004, noise)
ndcg peaks within ~100 rounds: the ranking objective finds the same within-slate signal the binary bag already has.
A different objective on the same features adds no diversity; the gap needs different inputs.
"""
import os
import sys
import time

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

DATA = os.environ.get("DATA_DIR", "data"); PRE = os.environ.get("CACHE_PRE", "s4lw_")
NT = int(os.environ.get("N_THREADS", 4)); ROUNDS = int(os.environ.get("RG_ROUNDS", 2000)); PAT = int(os.environ.get("RG_PATIENCE", 200))
t0 = time.time()
X = np.load(f"{DATA}/{PRE}Xtr.npy"); y = np.load(f"{DATA}/{PRE}ytr.npy")
Xv = np.load(f"{DATA}/{PRE}Xva.npy"); yv = np.load(f"{DATA}/{PRE}yva.npy")
g = y.reshape(-1, 10).max(1) > 0                       # only slates with a click carry a ranking signal
keep = np.repeat(g, 10)
dtr = lgb.Dataset(X[keep], y[keep], group=np.full(g.sum(), 10), free_raw_data=True)
gv = yv.reshape(-1, 10).max(1) > 0; kv = np.repeat(gv, 10)
dva = lgb.Dataset(Xv[kv], yv[kv], group=np.full(gv.sum(), 10), reference=dtr)
prm = dict(objective=os.environ.get("RG_OBJ", "lambdarank"), lambdarank_truncation_level=10, eval_at=[10], learning_rate=0.05, num_leaves=63,
           min_data_in_leaf=200, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
           num_threads=NT, verbose=-1, seed=7)
m = lgb.train(prm, dtr, ROUNDS, valid_sets=[dva], callbacks=[lgb.early_stopping(PAT, verbose=False)])
print(f"[{time.time() - t0:5.0f}s] lambdarank: {m.best_iteration} rounds, val ndcg {m.best_score['valid_0']['ndcg@10']:.5f}")
s = m.predict(Xv, num_iteration=m.best_iteration).reshape(-1, 10)
sh = np.exp(s - s.max(1, keepdims=True)); sh /= sh.sum(1, keepdims=True)
bag = np.load(f"{DATA}/{PRE}pva_bag.npy").reshape(-1, 10)
p_any = 1 - np.prod(1 - np.clip(bag, 0, 1 - 1e-9), 1, keepdims=True)
p = (p_any * sh).ravel()
np.save(f"{DATA}/{PRE}rank_va.npy", p)
nr = lambda a: rankdata(a) / len(a)
within = lambda q: np.mean([roc_auc_score(yy, qq) for yy, qq in zip(yv.reshape(-1, 10)[gv][:20000], q.reshape(-1, 10)[gv][:20000])])
print(f"VAL AUC rank-model {roc_auc_score(yv, p):.5f}  bag {roc_auc_score(yv, bag.ravel()):.5f}  "
      f"within-slate rank {within(s.ravel()):.5f} bag {within(bag.ravel()):.5f}")
for w in (0.2, 0.35, 0.5):
    print(f"  bag + {w:.2f} rank-model: {roc_auc_score(yv, (1 - w) * nr(bag.ravel()) + w * nr(p)):.5f}")
