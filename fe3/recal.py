"""Event-conditional recalibration of the base: logit P = a + b*pb + sum_k (c_k g_k + d_k pb*g_k), g = event context features
(history length, last-click gap, prior events, user CTR, hours since cutoff, ...). Logistic regression, fit on training folds
(4 event folds x 2 seeds, as r8_gate). python fe3/recal.py [VD=4] [base_va] [feat list]"""
import sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata, norm
VD=int(sys.argv[1]) if len(sys.argv)>1 else 4
basef=sys.argv[2] if len(sys.argv)>2 else 'data/r8/box2_PROBE_P5_va.npy'
FS=sys.argv[3].split(',') if len(sys.argv)>3 else ['hlen','lastgap','nprior','pctr','tcut','h72','warm','pcl2','ne24','rate','pgap']
T0=1737936000-7*86400; CUT=T0+VD*86400
t=np.load('data/train.npz'); z=np.load('data/r8/pool_r6_rg.npz'); ri=z['va_rowidx']; y=z['y_va']
b=np.load(basef).astype(float); pb=norm.ppf((rankdata(b)-.5)/len(b)); ev=t['r_ev'][ri]
E=np.load('fe3/evfeat.npz'); X=E['X']; nm=list(E['names']); ets=E['ts']
def ctx(evi,tsx):
    G=[]
    for k in FS:
        if k=='tcut': v=np.log1p(np.maximum(tsx-CUT,0)/3600.)
        else: v=X[evi,nm.index(k)].astype(float)
        if k in ('lastgap','pgap','rate','span'): v=np.log1p(np.nan_to_num(v,nan=np.nanmedian(v)))
        elif k in ('hlen','nprior','h72','warm','ne24','pclick'): v=np.log1p(np.maximum(v,0))
        G.append(np.nan_to_num(v,nan=np.nanmean(v)))
    return np.stack(G,1)
G=ctx(ev,t['e_ts'][ev]); mu,sd=G.mean(0),G.std(0)+1e-9; G=(G-mu)/sd
D=lambda pb,G: np.column_stack([pb,G,pb[:,None]*G])
A=D(pb,G); ue=np.unique(ev); d=[]
oof=np.zeros((2,len(y)))
for si,seed in enumerate((7,11)):
    f=np.random.default_rng(seed).integers(0,4,len(ue))[np.searchsorted(ue,ev)]
    for k in range(4):
        tr,te=f!=k,f==k; lr=LogisticRegression(C=1.0,max_iter=500).fit(A[tr],y[tr]); s=lr.decision_function(A[te]); oof[si,te]=s
        d.append(roc_auc_score(y[te],s)-roc_auc_score(y[te],pb[te]))
d=np.array(d); print(f'recal VD{VD} feats={FS}: delta {d.mean():+.6f} pos {(d>0).sum()}/8 per-fold {np.round(d*1e4,2)} (1e-4)')
print('oof full AUC seed7',round(roc_auc_score(y,oof[0]),5),'base',round(roc_auc_score(y,b),5))
lr=LogisticRegression(C=1.0,max_iter=500).fit(A,y); coef=lr.coef_[0]; nF=len(FS)
print('slope',coef[0].round(3),'| main',dict(zip(FS,coef[1:1+nF].round(3))),'| x pb',dict(zip(FS,coef[1+nF:].round(3))))
np.save(f'fe3/recal_oof_d{VD}.npy',oof[0].astype(np.float32))
import pickle; pickle.dump(dict(lr=lr,mu=mu,sd=sd,FS=FS),open(f'fe3/recal_d{VD}.pkl','wb'))
