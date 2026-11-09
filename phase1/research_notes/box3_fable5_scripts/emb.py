import numpy as np, time, scipy.sparse as sp
from scipy.sparse.linalg import svds
t0=time.time()
SP='/tmp/claude-1640962601/-home-dcvetkovic-work-perftest-Huawei-TechArena-2026/de1f8bc8-3142-4fee-af89-958d5674c571/scratchpad/'
z=np.load('data/train.npz'); r_ev=z['r_ev']; r_user=z['r_user']; r_item=z['r_item']; r_click=z['r_click']
e_user=z['e_user']; e_ts=z['e_ts']; h_off=z['h_off']; h_item=z['h_item']; h_ts=z['h_ts']
nU=int(np.load('data/meta.npz')['n_users']); nI=int(np.load('data/meta.npz')['n_items'])
C4=1737331200+4*86400
# pre-C4 clicks: logged
lm=(r_click==1)&(e_ts[r_ev]<C4)
lu=r_user[lm]; li=r_item[lm]; lt=e_ts[r_ev[lm]]
# history entries with h_ts<C4 (all events)
ev_of_h=np.repeat(np.arange(len(e_user)), np.diff(h_off))
hm=h_ts<C4
hu=e_user[ev_of_h[hm]]; hi=h_item[hm]; ht=h_ts[hm]
U=np.concatenate([lu,hu]); I=np.concatenate([li,hi]); T=np.concatenate([lt,ht])
pair=U.astype(np.int64)*nI+I.astype(np.int64); key=np.unique((pair<<21)|((T-1700000000)//60).astype(np.int64))
pair=key>>21; cu=pair//nI; ci=pair%nI
print('unique pre-C4 clicks',len(key),'items with clicks',len(np.unique(ci)), time.time()-t0)
n_i=np.bincount(ci,minlength=nI).astype(float); n_u=np.bincount(cu,minlength=nU).astype(float)
X=sp.csr_matrix((np.ones(len(cu)),(cu,ci)),shape=(nU,nI)); X.sum_duplicates()
X.data=np.log1p(X.data)
du=np.asarray(X.sum(1)).ravel(); di=np.asarray(X.sum(0)).ravel()
Xn=sp.diags(1/np.sqrt(du+5))@X@sp.diags(1/np.sqrt(di+5))
K=14
u,s,vt=svds(Xn.astype(np.float64),k=K); o=np.argsort(-s); s=s[o]; vt=vt[o]
V=(vt.T*np.sqrt(s)).astype(np.float32)
print('svd done',time.time()-t0, s[:5])
# val events from pool
P=np.load('adx/pool_rg/pool_r6_rg.npz'); va=P['va_rowidx']; y=P['y_va']
assert np.all(va.reshape(-1,10)[:,0]%10==0) and np.all(np.diff(va.reshape(-1,10),axis=1)==1)
vev=r_ev[va.reshape(-1,10)[:,0]]; print('val events',len(vev), 'clicked', (y.reshape(-1,10).sum(1)>0).sum())
np.savez(SP+'emb14.npz', V=V, n_i=n_i, n_u=n_u, vev=vev, s=s)
# also user vectors for all users from pre-C4 clicks (for user-prototype tests), as mean of unit item vectors
Vn=V/np.linalg.norm(V,axis=1,keepdims=True)
Umean=np.zeros((nU,K),np.float32); np.add.at(Umean,cu,Vn[ci]); 
np.savez(SP+'umean.npz', Umean=Umean, cnt=n_u)
print('done',time.time()-t0)
