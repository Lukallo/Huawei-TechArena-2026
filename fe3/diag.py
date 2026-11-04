import numpy as np
from sklearn.metrics import roc_auc_score
t=np.load('data/train.npz'); z=np.load('data/r8/pool_r6_rg.npz'); ri=z['va_rowidx']; y=z['y_va'].astype(int)
b=np.load('data/r8/box2_PROBE_P5_va.npy').astype(float); ev=t['r_ev'][ri]
print('base range',b.min(),b.max(),b.mean(),'auc',roc_auc_score(y,b))
ue,inv=np.unique(ev,return_inverse=True)
ey=np.bincount(inv,y)>0; es=np.bincount(inv,b)
print('event-level auc of sum',roc_auc_score(ey,es))
# within-event: prob share
sh=b/es[inv]; m=ey[inv]
print('within-event auc (clicked events, share)',roc_auc_score(y[m],sh[m]))
# rows per position order? check if row order within event informative
pos=np.arange(len(ri))-np.searchsorted(inv,inv)
print('pos auc', roc_auc_score(y,-pos), 'ri sorted', np.all(np.diff(ri)>0))
from scipy.special import expit
for c in [-3,-2,-1]:
    p=expit(b+c); print(c,'event auc sum sigmoid',roc_auc_score(ey,np.bincount(inv,p)), 'max', roc_auc_score(ey,np.maximum.reduceat(b,np.r_[0,np.flatnonzero(np.diff(inv))+1]) if np.all(np.diff(inv)>=0) else -1))
o=np.lexsort((b,inv)); r=np.empty(len(b)); r[o]=np.arange(len(b))-np.searchsorted(inv[o],inv[o])
print('within-event rank auc',roc_auc_score(y[m],r[m]))
print('rows per event', np.bincount(np.bincount(inv)))
