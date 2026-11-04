import sys, json, multiprocessing as mp; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
import pandas as pd
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); ev=r_ev[rows]; f=fold(ev)
X=np.load("dl/box3_r170_X_c4.npy").astype(float); names=json.load(open("dl/box3_r170_X_columns.json"))["columns"]; k=names.index("box4_mnlx_g6s23s4")
NB=np.load("dl/box3_P5_nonblend_va.npy").astype(float).ravel(); p5=np.load("dl/box2_PROBE_P5_va.npy")
R=np.load("dl/box4_mnlx_g6s23s4_Rva.npy"); pos=pd.Series(np.arange(len(R)),index=R).reindex(rows).values; assert not np.isnan(pos).any(); pos=pos.astype(int)
arm=np.load("dl/box4_mnlx_g6s23s4_pt_va.npy").astype(float).ravel()[pos]; ctl=np.load("dl/box4_mnlx_g6s23s4_ctl_va.npy").astype(float).ravel()[pos]; ship=np.load("dl/box4_mnlx_g6s23s4_va.npy").astype(float).ravel()[pos]
from scipy.stats import spearmanr
print(f"mapped: shipped member file vs X_c4 column spearman {spearmanr(ship,X[:,k])[0]:.6f}; ctl vs shipped {spearmanr(ctl,ship)[0]:.5f}; arm vs ctl {spearmanr(arm,ctl)[0]:.5f}; alone AUC ship {AUC(y,ship):.5f} ctl {AUC(y,ctl):.5f} arm {AUC(y,arm):.5f}")
rn=lambda c: rankdata(c)/N; XP=np.column_stack([rn(X[:,j]) for j in range(29)])
def caruana(Xm,yy,steps=48):
    cnt=np.zeros(Xm.shape[1]); cur=np.zeros(len(yy))
    for t in range(steps):
        j=max(range(Xm.shape[1]),key=lambda j: AUC(yy,(cur*t+Xm[:,j])/(t+1))); cnt[j]+=1; cur=(cur*t+Xm[:,j])/(t+1)
    return cnt
variants={"P5":XP.copy()}
for nm,col in [("CTL",ctl),("ARM",arm)]:
    Xv=XP.copy(); Xv[:,k]=rn(col); variants[nm]=Xv
def job(a):
    nm,h=a; tr=np.isin(f,[(0,1),(2,3)][h]); return a,caruana(variants[nm][tr],y[tr])
jobs=[(nm,h) for nm in variants for h in (0,1)]
with mp.get_context("fork").Pool(4) as P: W=dict(P.map(job,jobs,chunksize=1))
pr=lambda c: norm.ppf(rankdata(c)/(N+1))
S={}
for nm in variants:
    s=np.zeros(N)
    for h,conf in [(0,(2,3)),(1,(0,1))]:
        mc=np.isin(f,conf); w=W[(nm,h)]; s[mc]=(pr(variants[nm]@(w/w.sum()))+NB)[mc]
    S[nm]=s
wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy")
def per(a,b,wt=None): return [ (AUC(y[f==c],a[f==c],sample_weight=None if wt is None else wt[f==c])-AUC(y[f==c],b[f==c],sample_weight=None if wt is None else wt[f==c]))*1e6 for c in range(4)]
print("member's Caruana count (train{0,1}/train{2,3}): P5-col",[W[("P5",h)][k] for h in (0,1)],"CTL",[W[("CTL",h)][k] for h in (0,1)],"ARM",[W[("ARM",h)][k] for h in (0,1)])
for lab,a,b in [("ARM swap − CTL swap",S["ARM"],S["CTL"]),("ARM swap − P5 refit",S["ARM"],S["P5"]),("CTL swap − P5 refit",S["CTL"],S["P5"]),("P5 refit − shipped P5",S["P5"],p5)]:
    print(f"{lab:24s} per half e-6 std {np.round(per(a,b),1)} | dw {np.round(per(a,b,wd),1)} | aw {np.round(per(a,b,wa),1)}")
