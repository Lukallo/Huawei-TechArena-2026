#!/usr/bin/env python3
"""box6: collaborative-family stacker screen. Base proxy = probit-rank(P5) + 0.010*z(L22B30);
LightGBM with init_score = per-fold logistic calibration of the base, features = the 6 L22 mean columns
(20/20 and 50/40, main+item) + SRS5 va (+ C2 carry if present) + the base itself; 4-fold cross-fit by event.
Report OOF AUC delta vs the calibrated base. usage: python box/box6_l22_stack.py
"""
import os, json, numpy as np, lightgbm as lgb
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import LogisticRegression
Z=np.load('adx/pool_rg/pool_r6_rg.npz'); y=Z['y_va'].astype(int); n=len(y)
p5=np.load('box2_PROBE_P5_va.npy').ravel()
B30=np.load('/tmp/opencode/l22/unz/data/r8/d6/lev2_L22B30_va.npy').ravel()
def z(v):
    v=np.asarray(v,np.float64); return (v-v.mean())/(v.std()+1e-12)
base=rankdata(p5)/n + 0.010*z(B30)
cols={}
for g in ('20_20','50_40'):
    for k in ('main','i'):
        cols[f'{g}_{k}']=z(np.load(f'box/work/l22/box6_l22_{g}_{k}_va.npy').ravel())
cols['SRS5']=z(np.load('box/work/l22/lev3_SRS5_va.npy').ravel())
if os.path.exists('box/work/l22/fable5_carry_d6.npy'):
    pass
X=np.column_stack([z(base)]+[cols[k] for k in cols]); names=['base']+list(cols)
print('features',X.shape, flush=True)
ev=np.repeat(np.arange(n//10),10); fold=(ev.astype(np.int64)*2654435761 % (2**32) % 4)
for LEAVES,ROUNDS in ((15,200),(31,300),(31,600)):
    oof=np.zeros(n); bo=np.zeros(n)
    for f in range(4):
        tr=fold!=f; te=~tr
        cal=LogisticRegression(C=1e6).fit(base[tr].reshape(-1,1),y[tr]); z0=cal.predict_proba(base.reshape(-1,1))[:,1]
        z0=np.log(np.clip(z0,1e-6,1-1e-6)/(1-np.clip(z0,1e-6,1-1e-6)))
        m=lgb.train(dict(objective='binary',learning_rate=.02,num_leaves=LEAVES,min_data_in_leaf=500,
                         feature_fraction=.7,bagging_fraction=.8,bagging_freq=1,lambda_l2=10,seed=0,verbose=-1,num_threads=16),
                    lgb.Dataset(X[tr],y[tr],init_score=z0[tr]),ROUNDS)
        oof[te]=z0[te]+m.predict(X[te],raw_score=True); bo[te]=z0[te]
    pr=1/(1+np.exp(-oof)); b=1/(1+np.exp(-bo))
    print(json.dumps(dict(leaves=LEAVES,rounds=ROUNDS,base=float(AUC(y,b)),oof=float(AUC(y,pr)),delta=float(AUC(y,pr)-AUC(y,b)),
                           folds=[float(AUC(y[fold==f],pr[fold==f])-AUC(y[fold==f],b[fold==f])) for f in range(4)])))
