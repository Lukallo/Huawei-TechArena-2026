"""Item popularity trend extrapolated to event time. python fe3/itrend.py VD"""
import sys, numpy as np
VD=int(sys.argv[1]); T0=1737936000-7*86400; CUT=T0+VD*86400
t=np.load('data/train.npz'); ets=t['e_ts']; rts=ets[t['r_ev']]; nI=50000; y=t['r_click']
d=(rts-T0)//86400
ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx'] if VD==4 else None
it=t['r_item'][ri]; tc=(ets[t['r_ev'][ri]]-CUT)/86400.
# per item per day clicks/imps, shrunk log ctr, weighted linear slope over days < VD
L=[];W=[]
for k in range(VD):
    m=d==k; n=np.bincount(t['r_item'][m],minlength=nI); c=np.bincount(t['r_item'][m],y[m],minlength=nI)
    L.append(np.log((c+0.63)/(n+10))); W.append(n/(n+10))
L=np.array(L); W=np.array(W); x=np.arange(VD)[:,None]-(VD-1)/2
xm=(W*x).sum(0)/W.sum(0); lm=(W*L).sum(0)/W.sum(0)
slope=(W*(x-xm)*(L-lm)).sum(0)/((W*(x-xm)**2).sum(0)+1e-3)
np.save(f'fe3/it_slope_d{VD}.npy',slope[it].astype(np.float32))
np.save(f'fe3/it_slopext_d{VD}.npy',(slope[it]*(tc+0.5)).astype(np.float32))
np.save(f'fe3/it_last_d{VD}.npy',(L[-1]-lm)[it].astype(np.float32))
# momentum check: day-level change correlation
print('corr(L1-L0, L3-L2)',np.corrcoef(L[1]-L[0],L[3]-L[2])[0,1].round(4),'corr(L2-L0,L3-L1)',np.corrcoef(L[2]-L[0],L[3]-L[1])[0,1].round(4))
