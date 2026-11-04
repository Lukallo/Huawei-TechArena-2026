import numpy as np, sys
t=np.load('data/train.npz'); ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']; r=np.load('fe3/rowfeat.npz')
for k in ['seen','clk']:
    np.save(f'fe3/c_{k}.npy',np.log1p(r[k][ri]).astype(np.float32))
np.save('fe3/c_seen0.npy',((r['seen'][ri]>0)&(r['clk'][ri]==0)).astype(np.float32))
