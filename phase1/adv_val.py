#!/usr/bin/env python3
"""Adversarial validation + importance reweighting. Train/eval differ (eval = first event after cutoff -> different
user-activity mix; that's why day-6/eval-like/LB disagree). Train a classifier to separate train-rows from
val-rows (using FEATURES only, no labels), derive each train row's eval-likeness, reweight training toward the
eval distribution, retrain the click model, compare on the held-out val split. Standard competition technique for
covariate shift. Legal: uses only val features, which are available at scoring time."""
import os, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
PRE = os.environ.get("PRE", "")
Xtr = np.load(f"data/{PRE}Xtr.npy"); ytr = np.load(f"data/{PRE}ytr.npy")
Xva = np.load(f"data/{PRE}Xva.npy"); yva = np.load(f"data/{PRE}yva.npy")
ntr=(len(ytr)//10)*10; nva=(len(yva)//10)*10
Xtr,ytr,Xva,yva = Xtr[:ntr],ytr[:ntr],Xva[:nva],yva[:nva]
Yv=yva.reshape(-1,10); hasv=Yv.max(1)==1
def within(p): P=p.reshape(-1,10); r=P.argsort(1).argsort(1); return r[hasv][Yv[hasv]==1].mean()/9
def ev(p,t): print(f"{t:34s} global {roc_auc_score(yva,p):.4f}  within {within(p):.4f}", flush=True)
pb = dict(objective="binary", learning_rate=0.03, num_leaves=127, min_data_in_leaf=200,
          feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, metric="auc", verbose=-1, num_threads=14)
t=time.time()
# baseline click model (unweighted)
d=lgb.Dataset(Xtr,ytr,params={"feature_pre_filter":False}); dv=lgb.Dataset(Xva,yva,reference=d)
m=lgb.train(pb,d,2000,valid_sets=[dv],callbacks=[lgb.early_stopping(150,verbose=False)]); NIT=m.best_iteration
ev(m.predict(Xva), f"baseline ({NIT}it)")

# adversarial classifier: train rows (0) vs val rows (1)
na=min(len(Xtr),200000); ra=np.random.default_rng(0).choice(len(Xtr),na,replace=False)
Xa=np.vstack([Xtr[ra],Xva]); ya=np.concatenate([np.zeros(na),np.ones(len(Xva))])
perm=np.random.default_rng(1).permutation(len(Xa)); cut=int(0.8*len(Xa))
da=lgb.Dataset(Xa[perm[:cut]],ya[perm[:cut]],params={"feature_pre_filter":False})
dva=lgb.Dataset(Xa[perm[cut:]],ya[perm[cut:]],reference=da)
ma=lgb.train(dict(pb,learning_rate=0.05),da,500,valid_sets=[dva],callbacks=[lgb.early_stopping(50,verbose=False)])
auc_adv=roc_auc_score(ya[perm[cut:]], ma.predict(Xa[perm[cut:]]))
print(f"adversarial AUC train-vs-val: {auc_adv:.4f}  (0.5=identical, >0.6=real shift)", flush=True)
p_eval = ma.predict(Xtr)                       # P(row looks like eval) for each train row
for clip in (5.0, 10.0, 20.0):
    w = np.clip(p_eval/(1-p_eval+1e-6), 1e-3, clip)  # importance weight toward eval dist
    w = w/ w.mean()
    dw=lgb.Dataset(Xtr,ytr,weight=w,params={"feature_pre_filter":False})
    mw=lgb.train(pb,dw,NIT)
    ev(mw.predict(Xva), f"reweighted (clip={clip})")
print(f"[{time.time()-t:.0f}s]", flush=True)
