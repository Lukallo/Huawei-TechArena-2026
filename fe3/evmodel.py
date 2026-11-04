"""Event any-click model. python fe3/evmodel.py VAL_DAY [tag] -> fe3/evp_{tag}_va.npy (pool va order) and _ev.npy"""
import sys, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from scipy.special import expit
VD=int(sys.argv[1]); tag=sys.argv[2] if len(sys.argv)>2 else f'd{VD}'
drop=sys.argv[3].split(',') if len(sys.argv)>3 else []
z=np.load('fe3/evfeat.npz'); names=list(z['names']); X=z['X']; ts=z['ts']; ec=z['eclick']; NT=int(z['NT'])
keep=[i for i,n in enumerate(names) if n not in drop]; X=X[:,keep]
T0=1737936000-7*86400; CUT=T0+VD*86400
t=np.load('data/train.npz')
tr=np.flatnonzero((ts[:NT]<CUT)&(ts[:NT]>=T0+86400))
# val targets: each user's first event at/after CUT
eu=t['e_user']; aft=np.flatnonzero(ts[:NT]>=CUT); _,fi=np.unique(eu[aft],return_index=True); va=aft[fi]
p=dict(objective='binary',learning_rate=0.05,num_leaves=63,min_data_in_leaf=200,feature_fraction=0.8,bagging_fraction=0.8,bagging_freq=1,verbose=-1,num_threads=6)
m=lgb.train(p,lgb.Dataset(X[tr],ec[tr]>0),400)
pv=m.predict(X[va],raw_score=True); print(f'VD{VD} event AUC val {roc_auc_score(ec[va]>0,pv):.5f} n={len(va)}')
imp=m.feature_importance('gain'); print(sorted(zip((imp/imp.sum()).round(3),[names[i] for i in keep]))[::-1][:10])
# broadcast to rows
ev_of_row=t['r_ev']
if VD==4:
    ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']; full=np.full(NT,np.nan); full[va]=pv
    col=full[ev_of_row[ri]]; assert not np.isnan(col).any(); np.save(f'fe3/evp_{tag}_va.npy',col.astype(np.float32))
else:
    full=np.full(NT,np.nan); full[va]=pv; np.save(f'fe3/evp_{tag}_va_rows.npy',np.stack([np.flatnonzero(np.isin(ev_of_row,va)),]).ravel())
# eval
pe=m.predict(X[NT:],raw_score=True); e=np.load('data/eval.npz'); ce=pe[e['r_ev']]
zz=np.load('data/r8/pool_r6_rg.npz'); rid=e['r_rowid']; o=np.argsort(rid); pos=o[np.searchsorted(rid[o],zz['ev_rowid'])]
np.save(f'fe3/evp_{tag}_ev.npy',ce[pos].astype(np.float32)); print('saved')
