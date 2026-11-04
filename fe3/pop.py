import numpy as np
T0=1737936000-7*86400; CUT=T0+4*86400; nI=50000
t=dict(np.load('data/train.npz')); ncut=np.searchsorted(t['e_ts'],CUT); pre=t['r_ev']<ncut; y=t['r_click']
c=np.bincount(t['r_item'][pre],y[pre],minlength=nI); n=np.bincount(t['r_item'][pre],minlength=nI)
ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']; it=t['r_item'][ri]
lc=np.log(c+1); ln=np.log(n+1); lctr=np.log((c+0.6)/(n+10))
for k,v in dict(lc=lc,ln=ln,lctr=lctr,lc2=(lc-lc.mean())**2,ln2=(ln-ln.mean())**2).items(): np.save(f'fe3/pp_{k}.npy',v[it].astype(np.float32))
