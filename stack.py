#!/usr/bin/env python3
"""Stacking / gated blending on the validation set with 5-fold cross-validation grouped by event.

Compares fixed rank blends with a meta-model that sees both models' ranks plus context features,
so it can learn *where* each model should be trusted more (a learned, per-row weighting)."""
import glob

import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

yva = np.load("data/yva.npy")
Xva = np.load("data/Xva.npy")
cols = open("data/cols.txt").read().split("\n")
lg = rankdata(np.load("data/pva.npy")) / len(yva)
nn = np.mean([rankdata(np.load(f)) for f in sorted(glob.glob("data/nn_va_seed*.npy"))], 0) / len(yva)
n_ev = len(yva) // 10
fold = np.repeat(np.random.default_rng(0).integers(0, 5, n_ev), 10)

ctx_names = ["hrs_since_cut", "h_len", "u_imp", "u_lc_all", "u_ctr", "i_lc_all", "in_hist_cnt", "ft_roc_evmax"]
ctx = np.column_stack([Xva[:, cols.index(c)] for c in ctx_names])
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def cv(make_pred):
    out = np.zeros(len(yva))
    for k in range(5):
        tr, te = fold != k, fold == k
        out[te] = make_pred(tr, te)
    return roc_auc_score(yva, out)


print(f"LightGBM alone            {roc_auc_score(yva, lg):.5f}")
print(f"SlateNet seed-bag alone   {roc_auc_score(yva, nn):.5f}")
for w in (0.3, 0.5, 0.7):
    print(f"fixed blend w_nn={w}       {roc_auc_score(yva, w * nn + (1 - w) * lg):.5f}")

# inverse-variance style: logistic regression on the two model logits (learns weights + scale)
A = np.column_stack([logit(lg), logit(nn)])
print(f"logistic stack (2 inputs) {cv(lambda tr, te: LogisticRegression(C=1.0).fit(A[tr], yva[tr]).predict_proba(A[te])[:, 1]):.5f}")

# gated mixture: meta-LightGBM sees both ranks + context, so the weighting can vary per row
B = np.column_stack([lg, nn, nn - lg, ctx])
prm = dict(objective="binary", learning_rate=0.03, num_leaves=15, min_data_in_leaf=2000, feature_fraction=0.8,
           lambda_l2=10, verbose=-1, num_threads=12)
print(f"gated meta-LightGBM       {cv(lambda tr, te: lgb.train(prm, lgb.Dataset(B[tr], yva[tr]), 300).predict(B[te])):.5f}")
