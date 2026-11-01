import os, sys, numpy as np, scipy.sparse as sp, torch
from scipy.sparse.linalg import svds
DATA=os.environ.get('DATA_DIR','data'); FT=sys.argv[1]; T0=1737331200; C=T0+4*86400
T=np.load(f'{DATA}/train.npz'); meta=np.load(f'{DATA}/meta.npz'); NU=int(meta['n_users']); NI=int(meta['n_items'])
rev=T['r_ev']; y=T['r_click'].astype(bool); ets=T['e_ts']; eu=T['e_user'].astype(np.int64); ri=T['r_item'].astype(np.int64)
pre_r=ets[rev]<C
cu=eu[rev[y&pre_r]]; ci=ri[y&pre_r]
cnt=np.diff(T['h_off']); he=np.repeat(np.arange(len(cnt)),cnt); hts=T['h_ts']; hm=hts<T0
cu=np.r_[cu,eu[he[hm]]]; ci=np.r_[ci,T['h_item'][hm].astype(np.int64)]
key=np.unique(cu*NI+ci); cu=key//NI; ci=key%NI
X=sp.csr_matrix((np.ones(len(cu)),(cu,ci)),shape=(NU,NI)); ucl=X.copy()
rn=np.asarray(X.sum(1)).ravel(); X=sp.diags(1/np.maximum(rn,1)**0.4)@X
cn=np.asarray(X.sum(0)).ravel(); X=X@sp.diags(1/np.maximum(cn,1)**0.35)
_,s,Vt=svds(X,k=24,random_state=0); o=np.argsort(-s); Vs=Vt[o].T
post=np.nonzero(ets>=C)[0]; o2=post[np.lexsort((ets[post],eu[post]))]
first=o2[np.r_[True,eu[o2][1:]!=eu[o2][:-1]]]
ordr=np.argsort(rev,kind='stable'); Cm=ri[ordr].reshape(-1,10); Ym=y[ordr].reshape(-1,10)
ev=first[Ym[first].any(1)]; rng=np.random.default_rng(0); ev=rng.permutation(ev)[:30000]
yy=Ym[ev]; pos=torch.tensor(yy.argmax(1))
def feats(Vk):
    Vk=Vk/(np.linalg.norm(Vk,axis=1,keepdims=True)+1e-9)
    U=np.asarray(ucl[eu[ev]]@Vk); U=U/(np.linalg.norm(U,axis=1,keepdims=True)+1e-9)
    return U[:,None,:]*Vk[Cm[ev]]          # E x 10 x K per-dim products
def auc(sc):
    p=sc[yy]; n=sc[~yy].reshape(-1,9); return ((p[:,None]>n).mean(1)+0.5*(p[:,None]==n).mean(1)).mean()
def fitdiag(F,name):
    F=torch.tensor(F,dtype=torch.float32); E=len(F); h=E//2; res=[]
    for tr,te in ((slice(0,h),slice(h,E)),(slice(h,E),slice(0,h))):
        w=torch.zeros(F.shape[2],requires_grad=True)
        opt=torch.optim.LBFGS([w],max_iter=200)
        def cl():
            opt.zero_grad(); z=(F[tr]*w).sum(-1); l=torch.nn.functional.cross_entropy(z,pos[tr])+1e-4*(w**2).sum(); l.backward(); return l
        opt.step(cl)
        sc=(F[te]*w).sum(-1).detach().numpy(); res.append(auc_part(sc,te)); 
        W=w.detach().numpy()
    print(f'{name:28s} diag-metric within AUC {np.mean(res):.4f}   plain cos {auc(F.sum(-1).numpy()):.4f}  weights {np.round(W,1)}')
def auc_part(sc,sl):
    yv=yy[sl]; p=sc[yv]; n=sc[~yv].reshape(-1,9); return ((p[:,None]>n).mean(1)+0.5*(p[:,None]==n).mean(1)).mean()
V=np.load(FT)['V'].astype(np.float64); Vc=V-V.mean(0); W=np.linalg.svd(Vc,full_matrices=False)[2]
Fft8=feats(Vc@W[:8].T); 
fitdiag(Fft8,'ft PCs 1-8 (prod)')
fitdiag(feats(Vc@W.T),'ft PCs 1-%d'%V.shape[1])
fitdiag(feats(Vs[:,:12]),'svd 1-12')
fitdiag(feats(Vs[:,:24]),'svd 1-24')
fitdiag(np.concatenate([Fft8,feats(Vs[:,:24])],2),'ft8 + svd24 (stacked)')
