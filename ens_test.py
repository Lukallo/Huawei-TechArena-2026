#!/usr/bin/env python3
"""Fast config/ensemble search on cached eval-like (v4loo) matrices. Reliable lever = diverse bag rank-average
+ structural backbone as init_score. Finds the best achievable global AUC on the LB-faithful split."""
import os, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata
PRE = os.environ.get("PRE", "v4loo_")
Xtr = np.load(f"data/{PRE}Xtr.npy"); ytr = np.load(f"data/{PRE}ytr.npy")
Xva = np.load(f"data/{PRE}Xva.npy"); yva = np.load(f"data/{PRE}yva.npy")
cols = open(f"data/{PRE}cols.txt").read().split() if os.path.exists(f"data/{PRE}cols.txt") else [f"f{i}" for i in range(Xtr.shape[1])]
Yv = yva.reshape(-1, 10) if len(yva) % 10 == 0 else None; hasv = Yv.max(1) == 1 if Yv is not None else None
def within(p):
    P = p.reshape(-1, 10); r = P.argsort(1).argsort(1); return r[hasv][Yv[hasv] == 1].mean() / 9.0
def ev(p, tag): print(f"{tag:40s} global {roc_auc_score(yva, p):.4f}" + (f"  within {within(p):.4f}" if Yv is not None else ""), flush=True)
print(f"feats {Xtr.shape[1]}  bb_col={'postU_pclick' in cols}", flush=True)

# backbone init_score from the structural column, if present
init_tr = init_va = None
if "postU_pclick" in cols:
    j = cols.index("postU_pclick"); lgt = lambda p: np.log(np.clip(p, 1e-7, 1-1e-7) / (1-np.clip(p, 1e-7, 1-1e-7)))
    init_tr = lgt(Xtr[:, j]).astype(np.float64); init_va = lgt(Xva[:, j]).astype(np.float64)

base = dict(objective="binary", learning_rate=0.03, num_leaves=127, min_data_in_leaf=200,
            feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric="auc", verbose=-1, num_threads=14)
dtr = lgb.Dataset(Xtr, ytr, params={"feature_pre_filter": False})
dva = lgb.Dataset(Xva, yva, reference=dtr)
t = time.time()
m = lgb.train(base, dtr, 2000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False)])
NIT = m.best_iteration; ev(m.predict(Xva), f"single binary ({NIT}it)")

# with backbone init_score
if init_tr is not None:
    dtr2 = lgb.Dataset(Xtr, ytr, init_score=init_tr, params={"feature_pre_filter": False})
    m2 = lgb.train(base, dtr2, NIT)
    ev(m2.predict(Xva, raw_score=True) + init_va, "single binary + backbone init")

# diverse bag, rank-averaged (our 4 configs) + backbone
cfgs = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500),
        dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200),
        dict(num_leaves=15, min_data_in_leaf=3000, feature_fraction=0.5, learning_rate=0.02, n=1500),
        dict(num_leaves=31, min_data_in_leaf=2000, feature_fraction=0.35, learning_rate=0.02, lambda_l2=30, n=1800),
        dict(num_leaves=255, min_data_in_leaf=100, feature_fraction=0.6, learning_rate=0.02, n=1500),
        dict(num_leaves=127, min_data_in_leaf=200, feature_fraction=0.7, learning_rate=0.015, lambda_l2=5, n=2500)]
rk = np.zeros(len(yva)); preds = []
for i, cf in enumerate(cfgs):
    n = cf.pop("n"); prm = dict(base, **cf)
    for seed in (0, 1):
        prm["seed"] = seed
        d = lgb.Dataset(Xtr, ytr, init_score=init_tr, params={"feature_pre_filter": False})
        mm = lgb.train(prm, d, n)
        p = mm.predict(Xva, raw_score=True) + (init_va if init_va is not None else 0)
        preds.append(p); rk += rankdata(p)
    ev(rk / len(preds) / len(yva), f"bag rank-avg (first {i+1} cfgs x2 seeds)")
print(f"[{time.time()-t:.0f}s]", flush=True)
