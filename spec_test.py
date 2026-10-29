#!/usr/bin/env python3
"""Idea B (29 Oct): a sparse-user specialist. Error concentrates in users with few known clicks (VAL_DAY=4 AUC 0.77 at
<= 9 clicks vs 0.84 at > 21, flat across lag within each group). Train LightGBM only on sparse-user rows of the tsf
K24 cache (same backbone init and params as pipeline.py), blend it into the general model on those rows only, and
score global AUC on the full validation set, with an event bootstrap CI.

  N_THREADS=6 python spec_test.py [max_clicks=15]
"""
import os
import sys

import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score

D = "data/spec"; P = "pt2tsn24_"
THR = int(sys.argv[1]) if len(sys.argv) > 1 else 15
NT = int(os.environ.get("N_THREADS", 6))
cols = open(f"{D}/{P}cols.txt").read().split()
Xtr = np.load(f"{D}/{P}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{D}/{P}ytr.npy")
Xva = np.load(f"{D}/{P}Xva.npy"); yva = np.load(f"{D}/{P}yva.npy"); p_gen = np.load(f"{D}/{P}pva_lgb.npy")
cu, cb = cols.index("u_clk"), cols.index("postU_pclick")
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
s_tr = np.asarray(Xtr[:, cu]) <= THR; s_va = Xva[:, cu] <= THR
print(f"sparse (u_clk <= {THR}): train rows {s_tr.mean():.3f}, val rows {s_va.mean():.3f}; "
      f"general AUC on sparse val {roc_auc_score(yva[s_va], p_gen[s_va]):.5f}, dense {roc_auc_score(yva[~s_va], p_gen[~s_va]):.5f}")

Xs = np.asarray(Xtr[s_tr]); ys = ytr[s_tr]
dtr = lgb.Dataset(Xs, ys, init_score=logit(Xs[:, cb]), free_raw_data=True)
Xv = Xva[s_va]; dva = lgb.Dataset(Xv, yva[s_va], init_score=logit(Xv[:, cb]), reference=dtr)
prm = dict(objective="binary", learning_rate=0.03, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.7,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric="auc", verbose=-1, num_threads=NT)
bst = lgb.train(prm, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(150), lgb.log_evaluation(200)])
z_spec = bst.predict(Xv, num_iteration=bst.best_iteration, raw_score=True) + logit(Xv[:, cb])
print(f"specialist AUC on sparse val {roc_auc_score(yva[s_va], z_spec):.5f} at {bst.best_iteration} iters")

nE = len(yva) // 10; rng = np.random.default_rng(0)
idx = [rng.integers(0, nE, nE) for _ in range(200)]
rows = [(e[:, None] * 10 + np.arange(10)).ravel() for e in idx]
for w in (0.3, 0.5, 0.7):
    z = logit(p_gen).copy(); z[s_va] = (1 - w) * z[s_va] + w * z_spec
    d_sp = roc_auc_score(yva[s_va], z[s_va]) - roc_auc_score(yva[s_va], p_gen[s_va])
    d = [roc_auc_score(yva[r], z[r]) - roc_auc_score(yva[r], p_gen[r]) for r in rows]
    print(f"w={w}: sparse-rows AUC {d_sp:+.5f} | global {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
np.save(f"{D}/spec_z_va_thr{THR}.npy", z_spec)
