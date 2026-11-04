"""Nonlinear one-feature-at-a-time residual scan: LGBM(base_probit, f) vs LGBM(base_probit), 4 event folds."""
import numpy as np, lightgbm as lgb, glob
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata, norm
t=np.load('data/train.npz'); z=np.load('data/r8/pool_r6_rg.npz'); ri=z['va_rowidx']; y=z['y_va']
b=np.load('data/r8/box2_PROBE_P5_va.npy').astype(float); pb=norm.ppf((rankdata(b)-.5)/len(b))
ev=t['r_ev'][ri]; ue=np.unique(ev); f=np.random.default_rng(3).integers(0,4,len(ue))[np.searchsorted(ue,ev)]
E=np.load('fe3/evfeat.npz'); X=E['X']; nm=list(E['names'])
feats={('e_'+k):X[ev,nm.index(k)] for k in nm}
R=np.load('fe3/rowfeat.npz'); feats['seen']=R['seen'][ri]; feats['clk']=R['clk'][ri]
for p in sorted(glob.glob('fe3/*.npy')):
    a=np.load(p)
    if a.shape==(len(y),) and not p.startswith('fe3\stack'): feats[p[4:-4]]=a
feats['tcut']=(t['e_ts'][ev]-(1737936000-3*86400))/3600.
P=dict(objective='binary',learning_rate=0.05,num_leaves=7,min_data_in_leaf=2000,verbose=-1,num_threads=8)
def cv(F):
    o=np.zeros(len(y))
    for k in range(4):
        m=lgb.train(P,lgb.Dataset(F[f!=k],y[f!=k]),150); o[f==k]=m.predict(F[f==k])
    return np.array([roc_auc_score(y[f==k],o[f==k]) for k in range(4)])
a0=cv(pb[:,None]); print('base-only lgb',a0.mean().round(5),flush=True)
res=[]
for k,v in feats.items():
    d=cv(np.stack([pb,v],1))-a0; res.append((d.mean(),(d>0).sum(),k)); print(f'{k:20s} {d.mean():+.6f} {(d>0).sum()}/4',flush=True)
