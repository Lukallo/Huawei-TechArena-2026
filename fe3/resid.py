"""Stack test: LGBM on val rows with base rank + candidate features, 4-fold event CV. python fe3/resid.py VD featset"""
import sys, numpy as np, lightgbm as lgb
from sklearn.metrics import roc_auc_score
from scipy.stats import rankdata, norm
VD=int(sys.argv[1]); T0=1737936000-7*86400; CUT=T0+VD*86400
t=np.load('data/train.npz'); z=np.load('data/r8/pool_r6_rg.npz'); ri=z['va_rowidx']; y=z['y_va']
b=np.load('data/r8/box2_PROBE_P5_va.npy').astype(float); pb=norm.ppf((rankdata(b)-.5)/len(b))
ev=t['r_ev'][ri]; it=t['r_item'][ri]; ets=t['e_ts']
nI=int(t['r_item'].max())+1; ncut=np.searchsorted(ets,CUT); pre=t['r_ev']<ncut
rts=ets[t['r_ev']]
def icnt(mask,w=None): return np.bincount(t['r_item'][mask],w,minlength=nI)
C={}
for h in (6,24,72):
    m=pre&(rts>=CUT-h*3600); n=icnt(m); c=icnt(m,t['r_click'][m]); C[f'ictr{h}']=((c+1)/(n+16))[it]; C[f'iimp{h}']=n[it]
n=icnt(pre); c=icnt(pre,t['r_click'][pre]); C['ictr']=((c+1)/(n+16))[it]
C['trend24']=np.log(C['ictr24']/C['ictr']); C['trend6']=np.log(C['ictr6']/C['ictr'])
C['tcut']=(ets[ev]-CUT)/3600.
# no-click-share: item impressions in events without click
E=np.load('fe3/evfeat.npz'); X=E['X']; nm=list(E['names'])
for k in ['pctr','hlen','lastgap','nprior','s_inh','hour']: C['e_'+k]=X[ev,nm.index(k)]
R=np.load('fe3/rowfeat.npz'); C['seen']=R['seen'][ri]; C['clk']=R['clk'][ri]; C['inh']=R['inh'][ri]
# hour-of-day item ctr match
hr=((rts//3600)%24)//3; m=pre; k=t['r_item'][m]*8+hr[m]
nh=np.bincount(k,minlength=nI*8); chh=np.bincount(k,t['r_click'][m],minlength=nI*8)
hev=((ets[ev]//3600)%24)//3; C['ihctr']=np.log(((chh[it*8+hev]+1)/(nh[it*8+hev]+16))/C['ictr'])
names=list(C); F=np.stack([C[k] for k in names]+[pb],1).astype(np.float32)
sel=sys.argv[2].split(',') if len(sys.argv)>2 else names
cols=[names.index(s) for s in sel]+[len(names)]
ue=np.unique(ev); f=np.random.default_rng(0).integers(0,4,len(ue))[np.searchsorted(ue,ev)]
p=dict(objective='binary',learning_rate=0.05,num_leaves=31,min_data_in_leaf=500,feature_fraction=0.9,verbose=-1,num_threads=6)
oof=np.zeros(len(y)); oo0=np.zeros(len(y))
for k in range(4):
    tr,te=f!=k,f==k
    m=lgb.train(p,lgb.Dataset(F[tr][:,cols],y[tr]),300); oof[te]=m.predict(F[te][:,cols])
    m0=lgb.train(p,lgb.Dataset(F[tr][:,[-1]],y[tr]),300); oo0[te]=m0.predict(F[te][:,[-1]])
d=[roc_auc_score(y[f==k],oof[f==k])-roc_auc_score(y[f==k],oo0[f==k]) for k in range(4)]
print('feats',sel,'delta per fold',np.round(d,5),'mean',np.mean(d).round(5))
imp=m.feature_importance('gain'); print(sorted(zip((imp/imp.sum()).round(3),[names[i] for i in cols[:-1]]+['base']))[::-1][:8])
np.save(f'fe3/stack_oof_d{VD}.npy',oof)
