#!/usr/bin/env python3
"""Does a RANKING objective beat pointwise binary on the LB-faithful eval-like split? Within-event ranking is
the dominant lever for the global-AUC metric (ablation: fixing within -> +0.082 global). We train on cached
v4loo (VAL_DAY=4) matrices so iteration is fast. Compares global AUC and within-event AUC."""
import os, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
PRE = os.environ.get("PRE", "v4loo_")
Xtr = np.load(f"data/{PRE}Xtr.npy"); ytr = np.load(f"data/{PRE}ytr.npy")
Xva = np.load(f"data/{PRE}Xva.npy"); yva = np.load(f"data/{PRE}yva.npy")
ntr = (len(ytr) // 10) * 10; nva = (len(yva) // 10) * 10
Xtr, ytr, Xva, yva = Xtr[:ntr], ytr[:ntr], Xva[:nva], yva[:nva]
gtr = np.full(ntr // 10, 10);
Yv = yva.reshape(-1, 10); hasv = Yv.max(1) == 1
print(f"train {ntr:,} rows / {ntr//10:,} events  val {nva:,} / {nva//10:,}  feats {Xtr.shape[1]}", flush=True)
def within(p):
    P = p.reshape(-1, 10); r = P.argsort(1).argsort(1); return r[hasv][Yv[hasv] == 1].mean() / 9.0
def evalp(p, tag):
    print(f"{tag:28s} global {roc_auc_score(yva, p):.4f}  within {within(p):.4f}", flush=True)

t = time.time()
# baseline: pointwise binary (our objective)
pb = dict(objective="binary", learning_rate=0.03, num_leaves=127, min_data_in_leaf=200,
          feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric="auc", verbose=-1, num_threads=14)
d_tr = lgb.Dataset(Xtr, ytr, params={"feature_pre_filter": False})
d_va = lgb.Dataset(Xva, yva, reference=d_tr)
m = lgb.train(pb, d_tr, 2000, valid_sets=[d_va], callbacks=[lgb.early_stopping(150, verbose=False)])
evalp(m.predict(Xva), f"binary ({m.best_iteration} it)")
print(f"  [{time.time()-t:.0f}s]", flush=True)

# lambdarank by event (within-event groups)
for obj in ("lambdarank", "rank_xendcg"):
    t = time.time()
    pr = dict(objective=obj, learning_rate=0.03, num_leaves=127, min_data_in_leaf=200,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10,
              metric="auc", verbose=-1, num_threads=14, label_gain=[0, 1], max_position=10)
    dr = lgb.Dataset(Xtr, ytr, group=gtr, params={"feature_pre_filter": False})
    mr = lgb.train(pr, dr, 1200)
    evalp(mr.predict(Xva), f"{obj}")
    print(f"  [{time.time()-t:.0f}s]", flush=True)
