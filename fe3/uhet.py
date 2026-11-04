"""User heterogeneity: user-specific repeat propensity and popularity taste. python fe3/uhet.py VD"""
import sys, numpy as np
VD=int(sys.argv[1]); T0=1737936000-7*86400; CUT=T0+VD*86400; nI=50000; nU=54456
t=dict(np.load('data/train.npz')); ets=t['e_ts']; ncut=np.searchsorted(ets,CUT)
R=np.load('fe3/rowfeat.npz'); inh=R['inh'][:len(t['r_ev'])]; y=t['r_click'].astype(float); ru=t['r_user']
pre=t['r_ev']<ncut
pop=np.bincount(t['r_item'][pre],y[pre],minlength=nI); lp=np.log(pop+1)
# user repeat ctr and novel ctr (pre-cutoff rows)
def uctr(m,prior,a=5):
    n=np.bincount(ru[m],minlength=nU); c=np.bincount(ru[m],y[m],minlength=nU); return (c+prior*a)/(n+a)
g_rep=y[pre&inh].mean(); g_nov=y[pre&~inh].mean()
urep=uctr(pre&inh,g_rep); unov=uctr(pre&~inh,g_nov)
# user's clicked-item popularity taste
cm=pre&(y==1); uc=np.bincount(ru[cm],minlength=nU); ulp=(np.bincount(ru[cm],lp[t['r_item'][cm]],minlength=nU)+lp.mean()*3)/(uc+3)
# user's popularity slope: mean lp of clicked minus mean lp of shown
us_=np.bincount(ru[pre],minlength=nU); ulps=(np.bincount(ru[pre],lp[t['r_item'][pre]],minlength=nU)+lp.mean()*3)/(us_+3)
ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']; u=ru[ri]; it=t['r_item'][ri]; h=inh[ri]
lo=lambda p: np.log(p/(1-p))
C=dict(rep=h*(lo(urep[u])-lo(g_rep)), nov=(~h)*(lo(unov[u])-lo(g_nov)), repnov=np.where(h,lo(urep[u])-lo(g_rep),lo(unov[u])-lo(g_nov)),
       popd=-np.abs(lp[it]-ulp[u]), popx=(lp[it]-lp.mean())*(ulp[u]-ulps[u]))
for k,v in C.items(): np.save(f'fe3/uh_{k}_d{VD}.npy',v.astype(np.float32))
from sklearn.metrics import roc_auc_score
print({k:round(roc_auc_score(y[ri],v),4) for k,v in C.items()}, 'g_rep',round(g_rep,4),'g_nov',round(g_nov,4))
