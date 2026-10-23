#!/usr/bin/env python3
"""Eval is ~97% taste-only events (3.3% have a repeat candidate) but our train/val are ~77%/23% taste-only.
Test whether matching the training distribution to eval helps the TASTE-ONLY (eval-faithful) ranking, and
quantify how much repeat events inflate our validation AUC."""
import os, time, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
PRE=os.environ.get("PRE","v4loo_")
Xtr=np.load(f"data/{PRE}Xtr.npy"); ytr=np.load(f"data/{PRE}ytr.npy")
Xva=np.load(f"data/{PRE}Xva.npy"); yva=np.load(f"data/{PRE}yva.npy")
cols=open(f"data/{PRE}cols.txt").read().split()
ntr=(len(ytr)//10)*10; nva=(len(yva)//10)*10
Xtr,ytr,Xva,yva=Xtr[:ntr],ytr[:ntr],Xva[:nva],yva[:nva]
ri=cols.index("in_hist_cnt") if "in_hist_cnt" in cols else cols.index("is_repeat_cand")
print("repeat col:", cols[ri], flush=True)
rep_row_tr=Xtr[:,ri]>0; rep_row_va=Xva[:,ri]>0
ev_rep_tr=rep_row_tr.reshape(-1,10).max(1); ev_rep_va=rep_row_va.reshape(-1,10).max(1)
print(f"train repeat-events {ev_rep_tr.mean():.3f}  val repeat-events {ev_rep_va.mean():.3f}  (eval=0.033)", flush=True)
Yv=yva.reshape(-1,10); hasv=Yv.max(1)==1
# masks for val events
nr_ev=~ev_rep_va                          # taste-only val events (eval-like)
nr_rows=np.repeat(nr_ev,10)
def auc_on(p, mask_rows, tag):
    print(f"  {tag:34s} AUC {roc_auc_score(yva[mask_rows], p[mask_rows]):.4f}", flush=True)
pb=dict(objective="binary",learning_rate=0.03,num_leaves=127,min_data_in_leaf=200,feature_fraction=0.7,
        bagging_fraction=0.8,bagging_freq=1,lambda_l2=10,metric="auc",verbose=-1,num_threads=14)
t=time.time()
# baseline: train on all
d=lgb.Dataset(Xtr,ytr,params={"feature_pre_filter":False}); dv=lgb.Dataset(Xva,yva,reference=d)
m=lgb.train(pb,d,2000,valid_sets=[dv],callbacks=[lgb.early_stopping(150,verbose=False)]); NIT=m.best_iteration
pb_=m.predict(Xva)
print(f"BASELINE (train all, {NIT}it):", flush=True)
auc_on(pb_, np.ones(nva,bool), "full val (our usual number)")
auc_on(pb_, nr_rows, "taste-only val (EVAL-FAITHFUL)")
auc_on(pb_, np.repeat(ev_rep_va,10), "repeat val events only")
# train only on taste-only events (match eval)
trmask=np.repeat(~ev_rep_tr,10)
d2=lgb.Dataset(Xtr[trmask],ytr[trmask],params={"feature_pre_filter":False})
m2=lgb.train(pb,d2,NIT)
print("TRAIN on taste-only events:", flush=True)
auc_on(m2.predict(Xva), nr_rows, "taste-only val (EVAL-FAITHFUL)")
# down-weight repeat training events
for w_rep in (0.3,0.1):
    w=np.where(np.repeat(ev_rep_tr,10), w_rep, 1.0)
    d3=lgb.Dataset(Xtr,ytr,weight=w,params={"feature_pre_filter":False})
    m3=lgb.train(pb,d3,NIT)
    print(f"DOWN-WEIGHT repeat events x{w_rep}:", flush=True)
    auc_on(m3.predict(Xva), nr_rows, "taste-only val (EVAL-FAITHFUL)")
print(f"[{time.time()-t:.0f}s]", flush=True)
