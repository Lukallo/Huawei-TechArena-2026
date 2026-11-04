"""Item->item click transitions from user click sequences before cutoff. python fe3/trans.py VD"""
import sys, numpy as np
VD=int(sys.argv[1]); T0=1737936000-7*86400; CUT=T0+VD*86400; nI=50000
t=dict(np.load('data/train.npz')); ets=t['e_ts']; ho=t['h_off']; hi=t['h_item']; ht=t['h_ts']
# sequence pairs: from histories of every event before cutoff, consecutive (h[k],h[k+1]); dedupe by (user,ts_k+1)
ncut=np.searchsorted(ets,CUT); hl=np.diff(ho); hev=np.repeat(np.arange(len(hl)),hl)
m=(hev[1:]==hev[:-1])&(hev[1:]<ncut)
a=hi[:-1][m].astype(np.int64); b=hi[1:][m].astype(np.int64); u=t['e_user'][hev[1:][m]].astype(np.int64); s=ht[1:][m]
key=np.unique(np.stack([u,s,a,b],1),axis=0); a,b=key[:,2],key[:,3]
pk,pc=np.unique(a*nI+b,return_counts=True); out=np.bincount(a,minlength=nI).astype(float); inn=np.bincount(b,minlength=nI).astype(float)
print('pairs',len(a),'unique',len(pk),'self-trans share',(a==b).mean().round(4))
ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']; ev=t['r_ev'][ri]; it=t['r_item'][ri].astype(np.int64)
F=np.zeros(len(ri)); F1=np.zeros(len(ri))
for lag,w in ((1,1.),(2,.5),(3,.33)):
    idx=ho[ev+1]-lag; ok=idx>=ho[ev]; src=np.where(ok,hi[np.clip(idx,0,len(hi)-1)],0).astype(np.int64)
    k=src*nI+it; p=np.searchsorted(pk,k); p[p>=len(pk)]=0; c=np.where((pk[p]==k)&ok,pc[p],0)
    lift=np.log((c+0.1)/(out[src]*inn[it]/len(a)+0.1)); lift[~ok]=0
    F+=w*lift*(src!=it)
    if lag==1: F1=lift*(src!=it)
np.save(f'fe3/tr_w_d{VD}.npy',F.astype(np.float32)); np.save(f'fe3/tr_1_d{VD}.npy',F1.astype(np.float32))
from sklearn.metrics import roc_auc_score
y=t['r_click'][ri]; print('auc',round(roc_auc_score(y,F),4),round(roc_auc_score(y,F1),4))
