"""User x time-bucket (and x day-type) event click propensity vs the user's overall propensity. python fe3/utb.py VD"""
import sys, numpy as np
sys.path.insert(0,'fe3'); from common import rows, T0
VD=int(sys.argv[1]); CUT=T0+VD*86400; nU=54456
t=dict(np.load('data/train.npz')); ets=t['e_ts']; ncut=np.searchsorted(ets,CUT)
ec=np.bincount(t['r_ev'],t['r_click'],minlength=len(ets))[:ncut]; eu=t['e_user'][:ncut].astype(np.int64)
ri,_,_=rows(VD); ev=t['r_ev'][ri]; u=t['e_user'][ev].astype(np.int64)
n=np.bincount(eu,minlength=nU); c=np.bincount(eu,ec,minlength=nU); g=ec.mean(); uc=(c+3*g)/(n+3)
lo=lambda p: np.log(p/(1-p))
out={}
for nm,key,vkey,K in (('tb',t['e_tb'][:ncut],t['e_tb'][ev],4),('dt',t['e_dt'][:ncut],t['e_dt'][ev],2),('h3',(ets[:ncut]%86400)//10800,(ets[ev]%86400)//10800,8)):
    k=eu*K+key; nk=np.bincount(k,minlength=nU*K); ck=np.bincount(k,ec,minlength=nU*K); q=u*K+vkey
    p=(ck[q]+5*uc[u])/(nk[q]+5); out[nm]=lo(p)-lo(uc[u])
for k,v in out.items(): np.save(f'fe3/utb_{k}_d{VD}.npy',v.astype(np.float32))
