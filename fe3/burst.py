import numpy as np
from sklearn.metrics import roc_auc_score
T0=1737936000-7*86400; CUT=T0+4*86400; nI=50000
t=dict(np.load('data/train.npz')); ets=t['e_ts']; rts=ets[t['r_ev']]; y=t['r_click']
ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']; it=t['r_item'][ri]; tc=(ets[t['r_ev'][ri]]-CUT)/3600
pre=rts<CUT; n=np.bincount(t['r_item'][pre],minlength=nI); c=np.bincount(t['r_item'][pre],y[pre],minlength=nI); base=(c+0.6)/(n+10)
# autocorrelation check at hour scale: CTR in [CUT-6h,CUT) vs [CUT-12h,CUT-6h)  and vs val outcome
for h in (2,6,12):
    m=pre&(rts>=CUT-h*3600); nh=np.bincount(t['r_item'][m],minlength=nI); ch=np.bincount(t['r_item'][m],y[m],minlength=nI)
    dev=np.log((ch+base*5)/(nh+5)/base)
    v=dev[it]; np.save(f'fe3/bu_{h}.npy',v.astype(np.float32)); np.save(f'fe3/bu_{h}x.npy',(v*np.exp(-tc/h)).astype(np.float32))
    # also impression count surge (recommender pushing it)
    ni=np.log((nh+1)/(n*h/(4*24)+1)); np.save(f'fe3/bi_{h}.npy',ni[it].astype(np.float32))
    print(h,'auc dev',round(roc_auc_score(y[ri],v),4),'imp surge',round(roc_auc_score(y[ri],ni[it]),4))
