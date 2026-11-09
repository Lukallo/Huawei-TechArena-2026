#!/usr/bin/env python3
"""Learned blend of the bagged LightGBM, SlateNet and ChoiceNet (issue #23, docs/PROBE_TRANSFORMER.md section 20).

Each model's scores become probit(rank / (n + 1)) over its whole file, so validation and eval inputs share one scale
whatever the model's own calibration (the bag outputs ranks). Weights are a logistic regression on those columns.

  validation (VAL_DAY=4 rows, ovn_Rva order):
    bag        data/ovn_pva_bag.npy            (val_bag.py)
    slatenet   data/ovn_nn_va_seed<S>.npy      (CACHE_PRE=ovn_ python slatenet.py val)
    choicenet  data/cn_val_<TAG>.npy           (choicenet.py, logits per event, 11 columns)
    freshmf    data/fm_val.npy                 (freshmf.py; used when present)
  eval (keyed by rowid):
    bag        <run dir>/submission.csv        (pipeline.py final with BAG=1 BACKBONE=1)
    slatenet   data/nn_ev_seed<S>.npy          (python slatenet.py final; row order of data/final_Rev.npy)
    choicenet  data/cn_ev_<TAG>.npz            (FINAL=1 python choicenet.py data)
    freshmf    data/fm_ev.npz                  (FINAL=1 python freshmf.py)

  python learned_blend.py                                   # validation only: weights, cross-fitted gain, CIs
  python learned_blend.py data/run_final/submission.csv     # also writes submission_blend.csv
"""
import os
import sys

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEEDS = [int(s) for s in os.environ.get("NN_SEEDS", "0").split(",")]
TAG = os.environ.get("CN_TAG", "ft_p10_k1")
pr = lambda s: norm.ppf(rankdata(s) / (len(s) + 1))
rng = np.random.default_rng(0)

y = np.load("data/ovn_yva.npy").astype(np.float64); nE = len(y) // 10
L = np.load(f"data/cn_val_{TAG}.npy"); cn = (L - np.logaddexp.reduce(L, 1, keepdims=True))[:, :10].ravel()
V = {"bag": np.load("data/ovn_pva_bag.npy"),
     "slatenet": np.mean([np.load(f"data/ovn_nn_va_seed{s}.npy") for s in SEEDS], 0),
     "choicenet": cn}
if os.path.exists("data/fm_val.npy"):
    V["freshmf"] = np.load("data/fm_val.npy")
names = list(V)
Z = np.stack([pr(V[k]) for k in names], 1)
for k in names:
    print(f"{k:10s} val AUC {roc_auc_score(y, V[k]):.5f}")
print("correlation of probit ranks:\n", np.round(np.corrcoef(Z.T), 3))

fold = np.repeat(rng.random(nE) < 0.5, 10); out = np.zeros(len(y))
for f in (True, False):
    lr = LogisticRegression(C=10.0, max_iter=1000).fit(Z[fold == f], y[fold == f])
    out[fold != f] = lr.decision_function(Z[fold != f])
eq = Z.mean(1)
B = [(rng.integers(0, nE, nE)[:, None] * 10 + np.arange(10)).ravel() for _ in range(200)]
base = Z[:, 0]


def gain(s):
    d = [roc_auc_score(y[b], s[b]) - roc_auc_score(y[b], base[b]) for b in B]
    return f"{roc_auc_score(y, s) - roc_auc_score(y, base):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]"


print(f"learned blend (cross-fitted) vs bag: {gain(out)}")
print(f"equal-weight probit blend vs bag:    {gain(eq)}")
o2 = np.zeros(len(y)); Z2 = Z[:, :2]
for f in (True, False):
    o2[fold != f] = LogisticRegression(C=10.0, max_iter=1000).fit(Z2[fold == f], y[fold == f]).decision_function(Z2[fold != f])
d = [roc_auc_score(y[b], out[b]) - roc_auc_score(y[b], o2[b]) for b in B]
print(f"learned blend vs bag+slatenet only:  {roc_auc_score(y, out) - roc_auc_score(y, o2):+.5f} "
      f"[{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]  (what the extra families add)")
lr = LogisticRegression(C=10.0, max_iter=1000).fit(Z, y); w = lr.coef_.ravel()
print("weights fitted on all validation rows:", dict(zip(names, np.round(w, 4))))

if len(sys.argv) > 1:                                                              # build the blended submission
    import csv
    sub = np.genfromtxt(sys.argv[1], delimiter=",", skip_header=1, dtype=str)
    rowid = sub[:, 0]; idx = {r: i for i, r in enumerate(rowid)}
    Ev = np.load("data/eval.npz")
    nn_rows = Ev["r_rowid"][np.load("data/final_Rev.npy")]
    nn = np.mean([np.load(f"data/nn_ev_seed{s}.npy") for s in SEEDS], 0)
    c = np.load(f"data/cn_ev_{TAG}.npz")
    cols = {"bag": sub[:, 1].astype(np.float64), "slatenet": np.empty(len(rowid)), "choicenet": np.empty(len(rowid))}
    cols["slatenet"][[idx[r] for r in nn_rows]] = nn
    cols["choicenet"][[idx[r] for r in c["rowid"]]] = c["logp"]
    if "freshmf" in names:
        fm = np.load("data/fm_ev.npz"); cols["freshmf"] = np.empty(len(rowid))
        cols["freshmf"][[idx[r] for r in fm["rowid"]]] = fm["logp"]
    Ze = np.stack([pr(cols[k]) for k in names], 1)
    s = Ze @ w
    p = rankdata(s) / len(s)
    assert len(np.unique(rowid)) == len(rowid) == 529390 and np.isfinite(p).all()
    with open("submission_blend.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.writer(f); wr.writerow(["rowid", "predicted_probability"])
        for r, v in zip(rowid, p):
            wr.writerow([r, f"{v:.6g}"])
    print(f"wrote submission_blend.csv ({len(p):,} rows); corr with bag {np.corrcoef(Ze[:, 0], s)[0, 1]:.4f}")
