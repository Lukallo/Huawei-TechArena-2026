import os, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA=os.environ.get('DATA_DIR','data'); T0=1737331200; C=T0+4*86400
T=np.load(f'{DATA}/train.npz'); meta=np.load(f'{DATA}/meta.npz'); NU=int(meta['n_users']); NI=int(meta['n_items'])
rev=T['r_ev']; y=T['r_click'].astype(bool); ets=T['e_ts']; eu=T['e_user'].astype(np.int64); ri=T['r_item'].astype(np.int64)
pre_r=ets[rev]<C
imp=np.bincount(ri,minlength=NI); lw=np.log1p(imp)
cu=eu[rev[y&pre_r]]; ci=ri[y&pre_r]
cnt=np.diff(T['h_off']); he=np.repeat(np.arange(len(cnt)),cnt); hm=T['h_ts']<T0
cu=np.r_[cu,eu[he[hm]]]; ci=np.r_[ci,T['h_item'][hm].astype(np.int64)]
key=np.unique(cu*NI+ci); cu=key//NI; ci=key%NI
X=sp.csr_matrix((np.ones(len(cu)),(cu,ci)),shape=(NU,NI))
rn=np.asarray(X.sum(1)).ravel(); X=sp.diags(1/np.maximum(rn,1)**0.4)@X
cn=np.asarray(X.sum(0)).ravel(); X=X@sp.diags(1/np.maximum(cn,1)**0.35)
Us,s,Vt=svds(X,k=12,random_state=0); o=np.argsort(-s); V=Vt[o].T; Us=Us[:,o]
ncl=np.bincount(ci,minlength=NI); lc=np.log1p(ncl)
ok=ncl>=5
B=np.c_[np.ones(NI),lw,lw**2,lw**3,lc,lc**2,lc*lw][ok]
for d in range(12):
    v=V[ok,d]; coef,*_=np.linalg.lstsq(B,v,rcond=None); r2=1-((v-B@coef)**2).sum()/((v-v.mean())**2).sum()
    print(DATA,'svd dim',d+1,'R2 on item log-imp/log-clicks polys',round(r2,3))
# user side: relate to user activity / warm share
nw=np.bincount(eu[he[hm]],minlength=NU); ntr=np.bincount(eu[rev[y&pre_r]],minlength=NU); ok2=(nw+ntr)>=5
Bu=np.c_[np.ones(NU),np.log1p(nw),np.log1p(ntr),np.log1p(rn)][ok2]
for d in range(5):
    v=Us[ok2,d]; coef,*_=np.linalg.lstsq(Bu,v,rcond=None); print('  user dim',d+1,'R2 on (log warm clicks, log train clicks, log total)',round(1-((v-Bu@coef)**2).sum()/((v-v.mean())**2).sum(),3))
# exposure test: per-user mean loading of SKIPPED impressions on each svd dim, split-half by event parity
nr=~y
ue=eu[rev[nr]]; it=ri[nr]; par=(rev[nr]%2)
for d in range(12):
    v=V[it,d]
    a=np.bincount(ue[par==0],weights=v[par==0],minlength=NU)/np.maximum(np.bincount(ue[par==0],minlength=NU),1)
    b=np.bincount(ue[par==1],weights=v[par==1],minlength=NU)/np.maximum(np.bincount(ue[par==1],minlength=NU),1)
    m=(np.bincount(ue[par==0],minlength=NU)>=40)&(np.bincount(ue[par==1],minlength=NU)>=40)
    # and correlation of user exposure mean with user's click-taste coordinate
    print(f'  dim {d+1}: split-half corr of user exposure mean {np.corrcoef(a[m],b[m])[0,1]:.3f}   corr(exposure mean, user svd coord) {np.corrcoef(a[m],Us[m,d])[0,1]:+.3f}')
