#!/usr/bin/env python3
"""Within-event RELATIVE features: for a grouped-AUC ranking problem the signal is each candidate's value vs its
slate competitors, not its absolute value. Add (value - slate_max), (value - slate_mean), within-slate z-score and
fine-grained rank for the strongest base features, retrain, compare on day-6 (public-correlated) split."""
import os, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
PRE = os.environ.get("PRE", "")
Xtr = np.load(f"data/{PRE}Xtr.npy"); ytr = np.load(f"data/{PRE}ytr.npy")
Xva = np.load(f"data/{PRE}Xva.npy"); yva = np.load(f"data/{PRE}yva.npy")
cols = open(f"data/{PRE}cols.txt").read().split()
ntr = (len(ytr)//10)*10; nva = (len(yva)//10)*10
Xtr, ytr, Xva, yva = Xtr[:ntr], ytr[:ntr], Xva[:nva], yva[:nva]
Yv = yva.reshape(-1,10); hasv = Yv.max(1)==1
print(f"train {ntr:,} val {nva:,} feats {len(cols)}", flush=True)
def within(p): P=p.reshape(-1,10); r=P.argsort(1).argsort(1); return r[hasv][Yv[hasv]==1].mean()/9
def ev(p,t): print(f"{t:30s} global {roc_auc_score(yva,p):.4f}  within {within(p):.4f}", flush=True)

# strongest base features to add relative transforms for
KEY = [c for c in ["postU_pclick","sph_roc","ft_roc","svd_hq_cos","sph_full","ft_full","svd_full_cos","sph_kcos","postU_pany"] if c in cols]
print("relative transforms on:", KEY, flush=True)
def add_rel(X):
    n = X.shape[0]; extra = []
    for c in KEY:
        v = X[:, cols.index(c)].astype(np.float32).reshape(-1,10)
        mx = v.max(1,keepdims=True); mn = v.mean(1,keepdims=True); sd = v.std(1,keepdims=True)+1e-6
        rank = v.argsort(1).argsort(1).astype(np.float32)
        extra += [(v-mx).ravel(), (v-mn).ravel(), ((v-mn)/sd).ravel(), rank.ravel()]
    return np.column_stack([X] + extra)
Xtr2, Xva2 = add_rel(Xtr), add_rel(Xva)
newcols = cols + [f"{c}_{s}" for c in KEY for s in ("vmax","vmean","z","rk")]
print(f"added {Xtr2.shape[1]-Xtr.shape[1]} features -> {Xtr2.shape[1]} total", flush=True)

pb = dict(objective="binary", learning_rate=0.03, num_leaves=127, min_data_in_leaf=200,
          feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric="auc", verbose=-1, num_threads=14)
t=time.time()
d = lgb.Dataset(Xtr, ytr, params={"feature_pre_filter":False}); dv = lgb.Dataset(Xva, yva, reference=d)
m = lgb.train(pb, d, 2000, valid_sets=[dv], callbacks=[lgb.early_stopping(150, verbose=False)]); NIT=m.best_iteration
ev(m.predict(Xva), f"baseline ({NIT}it)")
d2 = lgb.Dataset(Xtr2, ytr, params={"feature_pre_filter":False}); dv2 = lgb.Dataset(Xva2, yva, reference=d2)
m2 = lgb.train(pb, d2, 2000, valid_sets=[dv2], callbacks=[lgb.early_stopping(150, verbose=False)])
ev(m2.predict(Xva2), f"+ within-slate relative ({m2.best_iteration}it)")
# importance of new feats
imp = m2.feature_importance(importance_type="gain"); order = np.argsort(imp)[::-1]
print("top-15 features by gain:", flush=True)
for i in order[:15]: print(f"   {newcols[i]:28s} {imp[i]:.0f}", flush=True)
print(f"[{time.time()-t:.0f}s]", flush=True)
