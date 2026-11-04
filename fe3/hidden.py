import numpy as np
t=np.load('data/train.npz'); e=np.load('data/eval.npz'); T0=1737936000-7*86400
# train clicks keyed (user, ts, item)
y=t['r_click']==1; rr=np.flatnonzero(y); ev=t['r_ev'][rr]
K=lambda u,s,i: (u.astype(np.int64)<<40)+((s-T0+10**7)//60<<20)+i  # rough unique key
ck=np.unique(K(t['e_user'][ev],t['e_ts'][ev],t['r_item'][rr]))
for nm,d in (('eval',e),('train',t)):
    hl=np.diff(d['h_off']); hev=np.repeat(np.arange(len(hl)),hl); m=d['h_ts']>=T0
    k=K(d['e_user'][hev[m]],d['h_ts'][m],d['h_item'][m]); f=np.isin(k,ck)
    print(nm,'hist clicks after T0',m.sum(),'matched to train click',f.mean().round(4))
# also: timestamp of history click equal to event timestamp?
