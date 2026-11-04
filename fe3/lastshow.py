"""Recency of the last impression of (user,item): hours since last show, last show clicked / not. python fe3/lastshow.py VD"""
import sys, numpy as np
sys.path.insert(0,'fe3'); from common import rows, T0
VD=int(sys.argv[1]); CUT=T0+VD*86400
t=dict(np.load('data/train.npz')); ets=t['e_ts']; ri,_,_=rows(VD)
ru=t['r_user'].astype(np.int64); it=t['r_item'].astype(np.int64); ts=ets[t['r_ev']]; y=t['r_click']
pre=ts<CUT; k_pre=ru[pre]*50000+it[pre]; o=np.lexsort((ts[pre],k_pre)); kp=k_pre[o]; tp=ts[pre][o]; yp=y[pre][o]
last=np.r_[kp[1:]!=kp[:-1],True]; K=kp[last]; LT=tp[last]; LY=yp[last]
q=ru[ri]*50000+it[ri]; p=np.searchsorted(K,q); p[p>=len(K)]=0; f=K[p]==q
gap=np.where(f,(ts[ri]-LT[p])/3600.,np.nan); ly=np.where(f,LY[p],-1)
cols={'ls_gapnc':np.where(f&(ly==0),-np.log1p(gap),-10.),'ls_gapc':np.where(f&(ly==1),-np.log1p(gap),-10.),'ls_recentnc':(f&(ly==0)&(gap<24)).astype(float)}
for k,v in cols.items(): np.save(f'fe3/{k}_d{VD}.npy',v.astype(np.float32))
print('shown before',f.mean().round(4),'last not clicked',(ly==0).mean().round(4))
