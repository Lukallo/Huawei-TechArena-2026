"""Rider gate identical to r8_gate.py rider mode, for VD 4 or 6. python fe3/g.py VD NAME COL.npy"""
import sys, numpy as np
from scipy.stats import rankdata, norm
from sklearn.metrics import roc_auc_score
sys.path.insert(0,'fe3'); from common import rows
VD=int(sys.argv[1]); name=sys.argv[2]; c=np.load(sys.argv[3]).astype(float)
ri,b,y=rows(VD); ev=np.load('data/train.npz')['r_ev'][ri]; c=np.nan_to_num(c,nan=np.nanmean(c))
pb=norm.ppf((rankdata(b)-.5)/len(b)); zc=(c-c.mean())/c.std(); W=np.linspace(-0.15,0.15,61); s=lambda w,m: pb[m]+w*zc[m]
ue=np.unique(ev); d=[]; ws=[]
for seed in (7,11):
    f=np.random.default_rng(seed).integers(0,4,len(ue))[np.searchsorted(ue,ev)]
    for k in range(4):
        tr,te=f!=k,f==k; w=W[int(np.argmax([roc_auc_score(y[tr],s(w,tr)) for w in W]))]; ws.append(w)
        d.append(roc_auc_score(y[te],s(w,te))-roc_auc_score(y[te],s(0.0,te)))
d=np.array(d); print(f'gate VD{VD} {name}: {d.mean():+.6f} pos {(d>0).sum()}/8 w~{np.median(ws):.3f} per-fold(1e-5) {np.round(d*1e5,1)} | standalone {roc_auc_score(y,c):.5f}')
