#!/usr/bin/env python3
"""Does a separate model on a DIFFERENT feature family stack with our main models? (issue #23, PROBE_TRANSFORMER s.22)

Family B uses no sphere, posterior or fine-tuned taste features: implicit ALS, spectral co-click, the starter
solution's co-click cosine, plain popularity / repeat / history counts. A LightGBM on B alone is trained on the
VAL_DAY=4 validation rows (2-fold by user, so out of fold), then stacked with the bag and SlateNet by a cross-fitted
logistic regression on probit ranks. Weaker than a B model trained on full training rows, so a lower bound.

  python familyb_test.py      # needs data/div_feats.npz (diversity_test.py build) and the blend inputs
"""
import os
import sys

import lightgbm as lgb
import numpy as np
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.argv = sys.argv[:1]; os.environ.setdefault("K_SVD", "14")
import pipeline as P  # noqa: E402

c = int(P.T0 + 4 * P.DAY)
R = np.load("data/ovn_Rva.npy"); y = np.load("data/ovn_yva.npy").astype(float); nE = len(y) // 10
co = P.starter_scores(c, P.T, R)                                                   # co-click cosine + CTR priors
D = dict(np.load("data/div_feats.npz"))
cols = open("data/ovn_cols.txt").read().split(); X = np.load("data/ovn_Xva.npy", mmap_mode="r")
plain = ["i_imp", "i_ctr", "u_imp", "u_ctr", "ui_imp", "in_hist_cnt", "in_hist_age_h", "is_last_clicked",
         "h_len", "h_since_last_h", "hrs_since_cut", "i_lc_1d", "i_lc_7d"]
S = co.reshape(-1, 10)
B = np.column_stack([co, (S - S.max(1, keepdims=True)).ravel(), np.argsort(np.argsort(-S, 1), 1).ravel()] +
                    [D[k] for k in sorted(D) if k.startswith(("als", "spec"))] +
                    [np.asarray(X[:, cols.index(k)]) for k in plain]).astype(np.float32)
rng = np.random.default_rng(0); fold = np.repeat(rng.random(nE) < 0.5, 10)
prm = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=500, feature_fraction=0.7,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=14)
fb = np.zeros(len(y))
for f in (True, False):
    fb[fold != f] = lgb.train(prm, lgb.Dataset(B[fold == f], y[fold == f]), 400).predict(B[fold != f], raw_score=True)
pr = lambda s: norm.ppf(rankdata(s) / (len(s) + 1))
Z = np.stack([pr(np.load("data/ovn_pva_bag.npy")), pr(np.load("data/ovn_nn_va_seed0.npy")), pr(fb)], 1)
print(f"family B alone: val AUC {roc_auc_score(y, fb):.5f}  (bag {roc_auc_score(y, Z[:, 0]):.5f})")
print("rank correlation with bag / SlateNet:", np.round(np.corrcoef(Z.T)[2, :2], 3))
fold2 = np.repeat(rng.random(nE) < 0.5, 10)


def cf(k):
    o = np.zeros(len(y))
    for f in (True, False):
        o[fold2 != f] = LogisticRegression(C=10, max_iter=1000).fit(Z[fold2 == f][:, :k], y[fold2 == f]).decision_function(Z[fold2 != f][:, :k])
    return o


a2, a3 = cf(2), cf(3)
Bs = [(rng.integers(0, nE, nE)[:, None] * 10 + np.arange(10)).ravel() for _ in range(200)]
d = [roc_auc_score(y[b], a3[b]) - roc_auc_score(y[b], a2[b]) for b in Bs]
print(f"bag+SlateNet {roc_auc_score(y, a2):.5f} -> + family B {roc_auc_score(y, a3):.5f}: "
      f"{roc_auc_score(y, a3) - roc_auc_score(y, a2):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
