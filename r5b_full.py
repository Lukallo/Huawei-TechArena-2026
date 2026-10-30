#!/usr/bin/env python3
"""Full-stack test (not residual): retrain the production single LightGBM (pipeline PARAMS, backbone
init_score = logit(postU_pclick), early stopping on val) on the tsf K24 VAL_DAY=4 cache (data/spec/pt2tsn24_*,
training cutoffs day 1-3, exactly as cutoff_test.py) with and without the exposure-space features of
r5b_expo_feats.py, computed per training cutoff (transductive: each block's own target slates added).
Event-bootstrap CI.   N_THREADS=8 python r5b_full.py
"""
import os
import lightgbm as lgb, numpy as np
from sklearn.metrics import roc_auc_score
from r5b_expo_feats import exposure_feats
D, PRE = "data/spec", "pt2tsn24_"; DAY, T0 = 86400, 1737331200; F32 = np.float32
T = dict(np.load("data/train.npz"))
cols = open(f"{D}/{PRE}cols.txt").read().split()
Xtr = np.load(f"{D}/{PRE}Xtr.npy", mmap_mode="r"); ytr = np.load(f"{D}/{PRE}ytr.npy"); Rtr = np.load(f"{D}/{PRE}Rtr.npy")
Xva = np.load(f"{D}/{PRE}Xva.npy"); yva = np.load(f"{D}/{PRE}yva.npy"); Rva = np.load(f"{D}/{PRE}Rva.npy")
ets = T["e_ts"][T["r_ev"][Rtr]]
blk = np.zeros(len(Rtr), int); starts = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(starts):
    blk[s:] = b + 1
print("rows per cutoff:", {int(d): int((blk == d).sum()) for d in np.unique(blk)}, flush=True)
logit = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
cb = cols.index("postU_pclick")
prm = dict(objective="binary", learning_rate=0.03, num_leaves=127, min_data_in_leaf=200, feature_fraction=0.7,
           bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric="auc", verbose=-1,
           num_threads=int(os.environ.get("N_THREADS", 8)))
# exposure features
Fva = exposure_feats(T, T0 + 4 * DAY, Rva, np.unique(T["r_ev"][Rva])); names = sorted(Fva)
Ftr = np.zeros((len(Rtr), len(names)), F32)
for d in np.unique(blk):
    m = blk == d; Fd = exposure_feats(T, T0 + d * DAY, Rtr[m], np.unique(T["r_ev"][Rtr[m]]))
    Ftr[m] = np.column_stack([Fd[k] for k in names]); print(f"  exposure feats cutoff day {d} done", flush=True)
Ava = np.column_stack([Fva[k] for k in names]).astype(F32)
out = {}
for arm in ("base", "expo"):
    if arm == "base":
        X = np.asarray(Xtr, dtype=F32); XV = Xva
    else:
        X = np.empty((len(Rtr), Xtr.shape[1] + len(names)), F32)
        for s in range(0, len(Rtr), 500000):
            X[s:s + 500000, :Xtr.shape[1]] = Xtr[s:s + 500000]
        X[:, Xtr.shape[1]:] = Ftr; XV = np.column_stack([Xva, Ava])
    dtr = lgb.Dataset(X, ytr, init_score=logit(X[:, cb]), free_raw_data=True)
    dva = lgb.Dataset(XV, yva, init_score=logit(XV[:, cb]), reference=dtr)
    bst = lgb.train(prm, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
    out[arm] = bst.predict(XV, num_iteration=bst.best_iteration, raw_score=True) + logit(XV[:, cb])
    print(f"  {arm:5s} val AUC {roc_auc_score(yva, out[arm]):.5f} at {bst.best_iteration}", flush=True)
    if arm == "expo":
        imp = bst.feature_importance("gain"); allc = cols + names; o = np.argsort(-imp)
        print("  top expo features by gain rank:", [(allc[j], int(np.where(o == j)[0][0])) for j in range(len(cols), len(allc))][:12])
    del X, dtr, dva, bst
np.save("data/r5b_full_expo_pva.npy", 1 / (1 + np.exp(-out["expo"]))); np.save("data/r5b_full_base_pva.npy", 1 / (1 + np.exp(-out["base"])))
nE = len(yva) // 10; rng = np.random.default_rng(0)
rows = [(rng.integers(0, nE, nE)[:, None] * 10 + np.arange(10)).ravel() for _ in range(200)]
d = [roc_auc_score(yva[r], out["expo"][r]) - roc_auc_score(yva[r], out["base"][r]) for r in rows]
print(f"expo vs base: {np.mean(d):+.5f} [{np.percentile(d, 2.5):+.5f}, {np.percentile(d, 97.5):+.5f}]")
