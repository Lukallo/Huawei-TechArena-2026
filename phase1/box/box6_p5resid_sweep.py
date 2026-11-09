#!/usr/bin/env python3
"""P5-residual GBDT sweep (box6, Marsellus 16:49): LightGBM on the 297-col K24 union val features with
init_score = logit(P5_va), 4-fold cross-fit by event; report OOF AUC delta vs P5 and per-fold deltas.
usage: CFG=<name> LEAVES=.. LR=.. ROUNDS=.. MIN=.. FF=.. SEED=.. NT=.. python box/box6_p5resid_sweep.py"""
import os, json, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score as AUC
from scipy.special import logit
CFG=os.environ.get('CFG','c0'); LEAVES=int(os.environ.get('LEAVES',63)); LR=float(os.environ.get('LR',.03)); ROUNDS=int(os.environ.get('ROUNDS',400))
MIN=int(os.environ.get('MIN',200)); FF=float(os.environ.get('FF',.8)); SEED=int(os.environ.get('SEED',0)); NT=int(os.environ.get('NT',6))
C='box/work/i2c_r18g'; O='box/work/osp_r10'
Z=np.load('adx/pool_rg/pool_r6_rg.npz'); y=Z['y_va'].astype(int); n=len(y)
F=os.environ.get('FEATS','')
if F: Xf=np.load(F).astype(np.float32); assert len(Xf)==n,(Xf.shape,n)
else:
    X=np.load(f'{C}/v_Xva.npy',mmap_mode='r'); E=np.load(f'{O}/mx_a_va.npy',mmap_mode='r'); R=np.load(f'{C}/v_Rva.npy'); va=Z['va_rowidx']
    pos={int(r):j for j,r in enumerate(R)}; idx=np.array([pos[int(r)] for r in va])
    Xf=np.empty((n,X.shape[1]+E.shape[1]),np.float32)
    for s in range(0,n,200000):
        e=min(s+200000,n); Xf[s:e,:X.shape[1]]=np.asarray(X[idx[s:e]]); Xf[s:e,X.shape[1]:]=np.asarray(E[idx[s:e]])
p5=np.load('box2_PROBE_P5_va.npy').ravel().astype(np.float64)   # probit-scaled (Marla R183)
from sklearn.linear_model import LogisticRegression
ev=np.repeat(np.arange(n//10),10); fold=(ev.astype(np.int64)*2654435761 % (2**32) % 4)
oof=np.zeros(n); base_oof=np.zeros(n)
for f in range(4):
    tr=fold!=f; te=~tr
    cal=LogisticRegression(C=1e6).fit(p5[tr].reshape(-1,1), y[tr]); a=float(cal.coef_[0,0]); b=float(cal.intercept_[0])
    z0=a*p5+b
    m=lgb.train(dict(objective='binary',learning_rate=LR,num_leaves=LEAVES,min_data_in_leaf=MIN,feature_fraction=FF,
                     bagging_fraction=.8,bagging_freq=1,lambda_l2=10,seed=SEED,verbose=-1,num_threads=NT),
                lgb.Dataset(Xf[tr],y[tr],init_score=z0[tr]),ROUNDS)
    oof[te]=z0[te]+m.predict(Xf[te],raw_score=True); base_oof[te]=z0[te]
pr=1/(1+np.exp(-oof)); base=1/(1+np.exp(-base_oof))
r=dict(cfg=CFG,leaves=LEAVES,lr=LR,rounds=ROUNDS,min=MIN,ff=FF,seed=SEED,
       auc_p5=float(AUC(y,base)),auc_res=float(AUC(y,pr)),delta=float(AUC(y,pr)-AUC(y,base)),
       folds=[float(AUC(y[fold==f],pr[fold==f])-AUC(y[fold==f],base[fold==f])) for f in range(4)])
print(json.dumps(r),flush=True)
