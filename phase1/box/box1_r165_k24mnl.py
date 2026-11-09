#!/usr/bin/env python3
"""box1 R165: 11-way softmax-with-outside GBDT (R78 / R95 objective: p_j = e^f_j / (1 + sum_k e^f_k), grad p - y, hess max(p(1-p), 1e-4))
on the PLAIN K24 pipeline caches (box/work/k24, 141 cols), FIXED rounds (no val selection): ROUNDS 140 for val / d6 (= R78's n* range
128-149), x1.42 for final (house convention). PRE in {v_, d6_, final_}.   PRE=d6_ SEED=0 python box/box1_r165_k24mnl.py
-> box/work/r165/k24mnl_<PRE>s<SEED>.npy = slate p (X?va / Xev row order)"""
import os, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
PRE = os.environ.get("PRE", "v_"); SEED = int(os.environ.get("SEED", 0)); D = "box/work/k24"; OUT = "box/work/r165"; os.makedirs(OUT, exist_ok=True)
Xtr = np.load(f"{D}/{PRE}Xtr.npy"); ytr = np.load(f"{D}/{PRE}ytr.npy").astype(np.float64)
Xte = np.load(f"{D}/{PRE}Xev.npy" if PRE == "final_" else f"{D}/{PRE}Xva.npy"); assert len(Xtr) % 10 == 0 and len(Xte) % 10 == 0
F0 = -1.77
def slate_p(f):
    z = f.reshape(-1, 10); m = np.maximum(z.max(1, keepdims=True), 0.0); e = np.exp(z - m); return (e / (np.exp(-m) + e.sum(1, keepdims=True))).ravel()
def fobj(preds, ds):
    p = slate_p(preds); return p - ytr, np.maximum(p * (1 - p), 1e-4)
P = dict(objective=fobj, learning_rate=0.05, num_leaves=255, min_data_in_leaf=200, feature_fraction=0.5, bagging_fraction=1.0,
         lambda_l2=10.0, max_bin=127, num_threads=int(os.environ.get("NT", 24)), seed=SEED, verbose=-1)
n = int(140 * (1.42 if PRE == "final_" else 1.0))
bst = lgb.train(P, lgb.Dataset(Xtr, label=ytr, init_score=np.full(len(Xtr), F0)), num_boost_round=n)
p = slate_p(bst.predict(Xte, raw_score=True) + F0); np.save(f"{OUT}/k24mnl_{PRE}s{SEED}.npy", p)
msg = f"R165 {PRE} seed {SEED}: {n} rounds, train rows {len(ytr):,}"
if PRE != "final_": msg += f", AUC {roc_auc_score(np.load(f'{D}/{PRE}yva.npy'), p):.5f}"
print(msg, flush=True)
