"""Popularity-shape and slate-PMI columns at VD. python fe3/small.py VD -> fe3/sm_{lc2,popd,pmi}_d{VD}.npy (rows order of common.rows)"""
import sys, numpy as np
sys.path.insert(0,'fe3'); from common import rows, T0
VD=int(sys.argv[1]); CUT=T0+VD*86400; nI=50000; nU=54456
t=dict(np.load('data/train.npz')); ncut=np.searchsorted(t['e_ts'],CUT); pre=t['r_ev']<ncut; y=t['r_click'].astype(float)
ri,_,_=rows(VD); it=t['r_item'][ri]; u=t['r_user'][ri]; ev=t['r_ev'][ri]
c=np.bincount(t['r_item'][pre],y[pre],minlength=nI); lc=np.log(c+1)
out={'lc2':(lc[it]-lc.mean())**2}
ru=t['r_user']; cm=pre&(y==1); uc=np.bincount(ru[cm],minlength=nU); ulp=(np.bincount(ru[cm],lc[t['r_item'][cm]],minlength=nU)+lc.mean()*3)/(uc+3)
out['popd']=-np.abs(lc[it]-ulp[u])
# slate pmi
o=np.argsort(t['r_ev'],kind='stable'); I=t['r_item'][o].reshape(-1,10).astype(np.int64)
P=I[:ncut]; a,b=np.triu_indices(10,1); keys=np.minimum(P[:,a],P[:,b])*nI+np.maximum(P[:,a],P[:,b]); uk,cnt=np.unique(keys.ravel(),return_counts=True); del keys
n=np.bincount(P.ravel(),minlength=nI).astype(float); tot=len(P)
# slate of each val row's event: all 10 items of that event
srt=np.argsort(t['r_ev'][o].reshape(-1,10)[:,0]); evrow=t['r_ev'][o].reshape(-1,10)[:,0]
S=I[np.searchsorted(evrow,ev)]  # (nrows,10)
pmi=np.zeros(len(ri))
for k in range(10):
    j=S[:,k]; key=np.minimum(it,j)*nI+np.maximum(it,j); p=np.searchsorted(uk,key); p[p>=len(uk)]=0
    cc=np.where(uk[p]==key,cnt[p],0); pmi+=np.where(j==it,0,np.log((cc+0.1)*tot*45/(n[it]*n[j]+1)))
out['pmi']=pmi/9
for k,v in out.items(): np.save(f'fe3/sm_{k}_d{VD}.npy',v.astype(np.float32))
print('ok',VD)
