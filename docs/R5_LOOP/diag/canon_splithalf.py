import os, numpy as np, scipy.sparse as sp
from scipy.sparse.linalg import svds
DATA=os.environ.get("DATA_DIR","data"); K=int(os.environ.get("K",20))
T=np.load(f'{DATA}/train.npz'); meta=np.load(f'{DATA}/meta.npz'); NU=int(meta['n_users']); NI=int(meta['n_items'])
rc=T['r_click'].astype(bool); u_ev=T['e_user'].astype(np.int64)
cu=u_ev[T['r_ev'][rc]]; ci=T['r_item'][rc].astype(np.int64)
cnt=np.diff(T['h_off']); hu=u_ev[np.repeat(np.arange(len(cnt)),cnt)]; hi=T['h_item'].astype(np.int64)
cu=np.r_[cu,hu]; ci=np.r_[ci,hi]
key=np.unique(cu*NI+ci)   # dedupe user-item
cu=key//NI; ci=key%NI
rng=np.random.default_rng(0); half=rng.random(NU)<.5
def emb(h):
    m=half[cu]==h; X=sp.csr_matrix((np.ones(m.sum()),(cu[m],ci[m])),shape=(NU,NI))
    rn=np.asarray(X.sum(1)).ravel(); X=sp.diags(1/np.maximum(rn,1)**0.4)@X
    cn=np.asarray(X.sum(0)).ravel(); X=X@sp.diags(1/np.maximum(cn,1)**0.35)
    _,s,Vt=svds(X,k=K,random_state=0); o=np.argsort(-s)
    return Vt[o].T, np.bincount(ci[m],minlength=NI), s[o]
A,sa,s1=emb(0); B,sb,s2=emb(1)
ok=(sa>=10)&(sb>=10)
def orth(M): q,_=np.linalg.qr(M-M.mean(0)); return q
for k in (K,):
    qa=orth(A[ok,:k]); qb=orth(B[ok,:k])
    cc=np.linalg.svd(qa.T@qb,compute_uv=False)
    print(DATA,'k',k,'canon corr',np.round(cc,3))
print('sing vals half0',np.round(s1/s1[0],3))
