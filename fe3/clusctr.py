"""User-cluster x item CTR (target encoding with impressions as negatives). python fe3/clusctr.py VD K"""
import sys, numpy as np, scipy.sparse as sp
from sklearn.utils.extmath import randomized_svd
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import roc_auc_score
VD=int(sys.argv[1]); KC=int(sys.argv[2]); T0=1737936000-7*86400; CUT=T0+VD*86400; nU,nI=54456,50000
t=dict(np.load('data/train.npz')); ets=t['e_ts']; ncut=np.searchsorted(ets,CUT); pre=t['r_ev']<ncut; y=t['r_click'].astype(float)
# user click matrix from histories of each user's latest pre-cutoff-or-target event + pre-cutoff clicks
ho=t['h_off']; hl=np.diff(ho); hev=np.repeat(np.arange(len(hl)),hl)
ri=np.load('data/r8/pool_r6_rg.npz')['va_rowidx']; vev=np.unique(t['r_ev'][ri])
m=(hev<ncut)|np.isin(hev,vev)
M=sp.csr_matrix((np.ones(m.sum(),np.float32),(t['e_user'][hev[m]],t['h_item'][m])),shape=(nU,nI)); M.data[:]=1
idf=np.log(nU/(1+np.asarray(M.sum(0)).ravel())).astype(np.float32); M=M@sp.diags(idf)
U,s,Vt=randomized_svd(M,48,n_iter=4,random_state=0); Uu=U*s; Uu/=np.linalg.norm(Uu,axis=1,keepdims=True)+1e-6
cl=MiniBatchKMeans(KC,random_state=0,batch_size=4096,n_init=3).fit_predict(Uu)
ru=t['r_user']; it=t['r_item'].astype(np.int64)
k=cl[ru[pre]].astype(np.int64)*nI+it[pre]
n=np.bincount(k,minlength=KC*nI); c=np.bincount(k,y[pre],minlength=KC*nI)
gi=(np.bincount(it[pre],y[pre],minlength=nI)+0.6)/(np.bincount(it[pre],minlength=nI)+10)
vu=ru[ri]; vi=it[ri]; kk=cl[vu].astype(np.int64)*nI+vi
for a in (5,20):
    p=(c[kk]+a*gi[vi])/(n[kk]+a); col=np.log(p/gi[vi])
    np.save(f'fe3/cc_k{KC}_a{a}_d{VD}.npy',col.astype(np.float32)); print(KC,a,'auc',round(roc_auc_score(y[ri],col),4),'cover',(n[kk]>0).mean().round(3))
