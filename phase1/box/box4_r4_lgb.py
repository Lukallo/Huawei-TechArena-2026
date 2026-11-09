#!/usr/bin/env python3
"""box4 R4: ONE calibrated LightGBM on box4's full K24 feature union (laptop 06:56 mandate).
Columns (all on the K24 cache rows {v_|final_}Rtr / v_Rva|final_Rev): production cache (141, every column) + J26c block
(expo 51 + G6 35 + L14 b0 70 + rg 16 = 172) + J40d rare-item (7) + L28 expoB (7) = 327. Binary logloss, init_score =
logit(postU_pclick) (the production backbone), lr 0.03, 63 leaves, min_data 300, feature/bagging fraction 0.8.
MODE=val: train frames days 1-3, scored day-4 rows; prints val AUC + logloss at fixed rounds (no tuning on val) and saves the
raw-probability predictions per checkpoint. MODE=final: train frames days 1-6, NR rounds, eval rows.
  MODE=val SEED=s NT=13 python box/box4_r4_lgb.py     -> box/work/box4_r4/val_seed{s}_nr{R}.npy
"""
import os
import time

import lightgbm as lgb
import numpy as np
from sklearn.metrics import log_loss, roc_auc_score

MODE = os.environ.get("MODE", "val"); SEED = int(os.environ.get("SEED", 0)); NT = int(os.environ.get("NT", 13))
CK = [int(x) for x in os.environ.get("CK", "300,600,900,1200").split(",")]; NR = int(os.environ.get("NR", 600))
O = "box/work/box4_r4"; os.makedirs(O, exist_ok=True)
t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:6.0f}s] seed {SEED}", *a, flush=True)
C, J, D = "box/work/k24/", "box/work/box4_j26/", "box/work/box4_j40dk24/"
pre = "v_" if MODE == "val" else "final_"
cols = open(C + f"{pre}cols.txt").read().split(); bb = cols.index("postU_pclick")
a, b = ("tr", "va") if MODE == "val" else ("ftr", "fev")
jd = np.load(D + f"j40d_{MODE}.npz"); eb = np.load(J + f"expoB_{MODE}.npz")


def frame(part):
    X = np.load(C + f"{pre}X{'tr' if part == 'tr' else ('va' if MODE == 'val' else 'ev')}.npy", mmap_mode="r")
    M = np.load(J + f"mx_c_{a if part == 'tr' else b}.npy", mmap_mode="r")
    k = "Ftr" if part == "tr" else "Ate"
    assert len(X) == len(M) == len(jd[k]) == len(eb[k])
    return np.hstack([np.asarray(X, np.float32), np.asarray(M, np.float32), jd[k].astype(np.float32), eb[k].astype(np.float32)])


Xtr = frame("tr"); ytr = np.load(C + f"{pre}ytr.npy").astype(np.int8)
Xte = frame("te")
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
itr, ite = logit(Xtr[:, bb].astype(np.float64)), logit(Xte[:, bb].astype(np.float64))
log(f"{MODE}: train {Xtr.shape}, test {Xte.shape}, pos rate {ytr.mean():.4f}")
P = dict(objective="binary", learning_rate=0.03, num_leaves=63, min_data_in_leaf=300, feature_fraction=0.8,
         bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, num_threads=NT, seed=SEED, verbose=-1)
ds = lgb.Dataset(Xtr, ytr, init_score=itr, free_raw_data=True); del Xtr
if MODE == "val":
    yte = np.load(C + "v_yva.npy").astype(np.int8); m = lgb.train(P, ds, num_boost_round=max(CK))
    for r in CK:
        p = 1 / (1 + np.exp(-(m.predict(Xte, num_iteration=r, raw_score=True) + ite)))
        np.save(f"{O}/val_seed{SEED}_nr{r}.npy", p.astype(np.float32))
        log(f"rounds {r}: val AUC {roc_auc_score(yte, p):.5f}  logloss {log_loss(yte, p):.5f}")
    imp = m.feature_importance("gain"); names = cols + [f"mxc{j}" for j in range(172)] + list(jd["names"]) + list(eb["names"])
    top = np.argsort(-imp)[:15]; log("top gain: " + ", ".join(f"{names[j]}" for j in top))
else:
    m = lgb.train(P, ds, num_boost_round=NR)
    p = 1 / (1 + np.exp(-(m.predict(Xte, raw_score=True) + ite))); np.save(f"{O}/final_seed{SEED}_nr{NR}.npy", p.astype(np.float32))
    log(f"final NR {NR}: saved, mean p {p.mean():.4f}")
