#!/usr/bin/env python3
"""box1 R163 member: pipeline.py's K24 GBDT bag model (BAG_CFGS[CFG], BACKBONE init = logit postU_pclick) trained on a cached frame set.
  DIR=box/work/k24s12 PRE=v_ CFG=0 SEED=1 python box/box1_r163_member.py   -> box/work/r163/<dirname>_<PRE>c<CFG>s<SEED>.npy (raw + init, X?va order)"""
import os, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score as A
D = os.environ["DIR"]; PRE = os.environ.get("PRE", "v_"); CFG = int(os.environ.get("CFG", 0)); SEED = int(os.environ.get("SEED", 1)); NT = int(os.environ.get("NT", 8))
CF = [dict(num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03, n=1500), dict(num_leaves=63, min_data_in_leaf=500, feature_fraction=0.5, learning_rate=0.02, n=1200)][CFG]
OUT = "box/work/r163"; os.makedirs(OUT, exist_ok=True)
cols = open(f"{D}/{PRE}cols.txt").read().split(); Xtr = np.load(f"{D}/{PRE}Xtr.npy"); ytr = np.load(f"{D}/{PRE}ytr.npy"); Xva = np.load(f"{D}/{PRE}Xva.npy"); yva = np.load(f"{D}/{PRE}yva.npy")
bb = lambda X: (lambda p: np.log(p / (1 - p)))(np.clip(X[:, cols.index("postU_pclick")].astype(np.float64), 1e-7, 1 - 1e-7))
cf = dict(CF); n = cf.pop("n")
prm = dict(objective="binary", bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=NT, seed=SEED, **cf)
m = lgb.train(prm, lgb.Dataset(Xtr, ytr, init_score=bb(Xtr), params={"feature_pre_filter": False}), n)
p = m.predict(Xva, raw_score=True) + bb(Xva)
print(f"R163 {D} {PRE} cfg{CFG} seed{SEED}: train rows {len(ytr):,}, AUC {A(yva, p):.5f}", flush=True)
np.save(f"{OUT}/{os.path.basename(D)}_{PRE}c{CFG}s{SEED}.npy", p)
