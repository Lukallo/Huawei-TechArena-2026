#!/usr/bin/env python3
"""Validation predictions of the FINAL-mode LightGBM (BAG=1 BACKBONE=1 BB_COL=postU_pclick), for fitting blend weights.

pipeline.py val trains a single model; the submission uses the bag (2 configs x 2 seeds, rank-averaged, trees on top
of logit(postU_pclick)). This script repeats the bag exactly as pipeline.py final does, on the cached VAL_DAY=4
training rows (CACHE_PRE=ovn_), and scores the validation rows.

  python val_bag.py        # reads data/ovn_{Xtr,ytr,Xva,yva}.npy, writes data/ovn_pva_bag.npy
"""
import lightgbm as lgb
import numpy as np
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

PRE = "data/ovn_"
cols = open(f"{PRE}cols.txt").read().split()
Xtr, ytr = np.load(f"{PRE}Xtr.npy"), np.load(f"{PRE}ytr.npy")
Xva, yva = np.load(f"{PRE}Xva.npy"), np.load(f"{PRE}yva.npy")
lgt = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
jb = cols.index("postU_pclick")
dtr = lgb.Dataset(Xtr, ytr, feature_name=cols, free_raw_data=False, params={"feature_pre_filter": False})
dtr.set_init_score(lgt(Xtr[:, jb]).astype(np.float64)); init_va = lgt(Xva[:, jb])
cfgs = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500),
        dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200)]
rk = np.zeros(len(Xva))
for cf in cfgs:
    cf = dict(cf); n = int(cf.pop("n") * 1.1)
    for seed in (1, 2):
        prm = dict(dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1,
                        num_threads=12, seed=seed), **cf)
        s = lgb.train(prm, dtr, n).predict(Xva, raw_score=True) + init_va
        print(f"  {cf} seed {seed}: val AUC {roc_auc_score(yva, s):.5f}", flush=True)
        rk += rankdata(s)
p = rk / rk.max()
np.save(f"{PRE}pva_bag.npy", p)
print(f"bag val AUC {roc_auc_score(yva, p):.5f}  (single model: {roc_auc_score(yva, np.load(f'{PRE}pva_lgb.npy')):.5f})")
