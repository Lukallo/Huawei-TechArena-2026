import numpy as np
from scipy.special import logsumexp
t=np.load('data/train.npz'); z=np.load('data/r8/pool_r6_rg.npz'); ri=z['va_rowidx']
b=np.load('data/r8/box2_PROBE_P5_va.npy').astype(float); ev=t['r_ev'][ri]
_,inv=np.unique(ev,return_inverse=True); assert np.all(np.diff(inv)>=0)
B=b.reshape(-1,10)
lse=logsumexp(B,1,keepdims=True); mx=B.max(1,keepdims=True)
s=np.sort(B,1)
cols={'share':B-lse,'lse':np.broadcast_to(lse,B.shape),'gap2':B-np.where(B==mx,s[:,-2:-1],mx),
      'rank':np.argsort(np.argsort(B,1),1).astype(float),'std':np.broadcast_to(B.std(1,keepdims=True),B.shape)}
for k,v in cols.items(): np.save(f'fe3/bs_{k}.npy',np.ascontiguousarray(v).ravel().astype(np.float32))
