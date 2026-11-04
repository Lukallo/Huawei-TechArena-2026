"""Co-slate PMI: is the candidate 'typical' of its slate-mates (recommender's current view of the user)?
python fe3/coslate.py VD -> fe3/cs_{pmi,clk}_d{VD}.npy"""
import sys, numpy as np
VD=int(sys.argv[1]); T0=1737936000-7*86400; CUT=T0+VD*86400
t=np.load('data/train.npz'); ets=t['e_ts']; ncut=np.searchsorted(ets,CUT); nI=50000
# rows are contiguous per event, 10 per event; reorder to event-major
o=np.argsort(t['r_ev'],kind='stable'); I=t['r_item'][o].reshape(-1,10); Y=t['r_click'][o].reshape(-1,10)
P=I[:ncut].astype(np.int64); Yp=Y[:ncut]
a,b=np.triu_indices(10,1)
keys=np.minimum(P[:,a],P[:,b])*nI+np.maximum(P[:,a],P[:,b])
uk,cnt=np.unique(keys.ravel(),return_counts=True); del keys
# co-click: j clicked given i shown with j  (directed)
A=np.r_[a,b]; B=np.r_[b,a]
kd=(P[:,A]*nI+P[:,B]).ravel(); yd=Yp[:,B].ravel()
kc=kd[yd==1]; ukc,cc=np.unique(kc,return_counts=True); del kd,yd
n=np.bincount(P.ravel(),minlength=nI).astype(float); ctr=(np.bincount(P.ravel(),Yp.ravel(),minlength=nI)+0.6)/(n+10)
tot=len(P)
if VD==4: ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']
else:
    aft=np.flatnonzero(ets>=CUT); _,fi=np.unique(t['e_user'][aft],return_index=True); va=np.sort(aft[fi]); ri=np.flatnonzero(np.isin(t['r_ev'],va))
ev=t['r_ev'][ri]; it=t['r_item'][ri].astype(np.int64); assert np.all(np.diff(ev[::10])!=0)
V=it.reshape(-1,10); pmi=np.zeros(V.shape); clk=np.zeros(V.shape); cnz=np.zeros(V.shape)
for j in range(10):
    for k in range(10):
        if j==k: continue
        key=np.minimum(V[:,j],V[:,k])*nI+np.maximum(V[:,j],V[:,k]); pos=np.searchsorted(uk,key); pos[pos>=len(uk)]=0
        c=np.where(uk[pos]==key,cnt[pos],0)
        pmi[:,j]+=np.log((c+0.1)*tot*45/(n[V[:,j]]*n[V[:,k]]+1)); cnz[:,j]+=c>0
        # P(click j | k shown with j) vs base ctr of j
        kd=V[:,k]*nI+V[:,j]; p2=np.searchsorted(ukc,kd); p2[p2>=len(ukc)]=0; c2=np.where(ukc[p2]==kd,cc[p2],0)
        clk[:,j]+=np.log((c2+ctr[V[:,j]]*3)/(c+3)/ctr[V[:,j]])
for nm,v in (('pmi',pmi/9),('clk',clk/9),('cnz',cnz)): np.save(f'fe3/cs_{nm}_d{VD}.npy',v.ravel().astype(np.float32))
from sklearn.metrics import roc_auc_score
y=t['r_click'][ri]; print({nm:round(roc_auc_score(y,np.load(f'fe3/cs_{nm}_d{VD}.npy')),4) for nm in ('pmi','clk','cnz')})
