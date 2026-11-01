import os, sys, numpy as np, scipy.sparse as sp, torch
from scipy.sparse.linalg import svds
from scipy.special import logit
from sklearn.metrics import roc_auc_score as A
FT=sys.argv[1]; PFX=sys.argv[2]; T0=1737331200; C=T0+4*86400
T=np.load('data/train.npz'); meta=np.load('data/meta.npz'); NU=int(meta['n_users']); NI=int(meta['n_items'])
rev=T['r_ev']; yb=T['r_click'].astype(bool); ets=T['e_ts']; eu=T['e_user'].astype(np.int64); ri=T['r_item'].astype(np.int64)
pre_r=ets[rev]<C
cu=eu[rev[yb&pre_r]]; ci=ri[yb&pre_r]
cnt=np.diff(T['h_off']); he=np.repeat(np.arange(len(cnt)),cnt); hm=T['h_ts']<T0
cu=np.r_[cu,eu[he[hm]]]; ci=np.r_[ci,T['h_item'][hm].astype(np.int64)]
key=np.unique(cu*NI+ci); cu=key//NI; ci=key%NI
X=sp.csr_matrix((np.ones(len(cu)),(cu,ci)),shape=(NU,NI)); ucl=X.copy()
rn=np.asarray(X.sum(1)).ravel(); X=sp.diags(1/np.maximum(rn,1)**0.4)@X
cn=np.asarray(X.sum(0)).ravel(); X=X@sp.diags(1/np.maximum(cn,1)**0.35)
_,s,Vt=svds(X,k=24,random_state=0); o=np.argsort(-s); Vs=Vt[o].T
E3=Vs[:,1:4]/np.linalg.norm(Vs[:,1:4],axis=0)
ue=eu[rev[pre_r]]; it=ri[pre_r]; nimp=np.bincount(ue,minlength=NU)
Sx=np.stack([np.bincount(ue,weights=E3[it,d],minlength=NU) for d in range(3)],1)/np.maximum(nimp,1)[:,None]
R=np.load(f'data/{PFX}_Rva.npy'); y=np.load(f'data/{PFX}_yva.npy').astype(bool); p=np.load(f'data/{PFX}_pva_lgb.npy')
n=len(R)//10; Cm=ri[R].reshape(n,10); Y=y.reshape(n,10); us=eu[rev[R]].reshape(n,10)[:,0]
V=np.load(FT)['V'].astype(np.float64); Vc=V-V.mean(0); W=np.linalg.svd(Vc,full_matrices=False)[2]
def prod(Vk):
    Vk=Vk/(np.linalg.norm(Vk,axis=1,keepdims=True)+1e-9)
    U=np.asarray(ucl[us]@Vk); U=U/(np.linalg.norm(U,axis=1,keepdims=True)+1e-9)
    return (U[:,None,:]*Vk[Cm]).astype(np.float32)
F=np.concatenate([prod(Vc@W.T),prod(Vs[:,:24]),(Sx[us][:,None,:]*E3[Cm]*100).astype(np.float32)],2)
F0=prod(Vc@W[:8].T)
F=torch.tensor(F); F0=torch.tensor(F0)
rng=np.random.default_rng(1); half=rng.random(n)<.5
L=logit(np.clip(p,1e-7,1-1e-7)).reshape(n,10)
def fitw(FF,tr):
    clk=tr&Y.any(1); pos=torch.tensor(Y[clk].argmax(1))
    w=torch.zeros(FF.shape[2],requires_grad=True); opt=torch.optim.LBFGS([w],max_iter=300)
    def cl():
        opt.zero_grad(); l=torch.nn.functional.cross_entropy((FF[clk]*w).sum(-1),pos)+1e-5*(w**2).sum(); l.backward(); return l
    opt.step(cl); return (FF*w).sum(-1).detach().numpy()
for nm,FF in (('ft8 only (control)',F0),('ftALL-PCs+svd24+exposure',F)):
    res=[]
    for tr in (half,~half):
        sc=fitw(FF,tr); scc=sc-sc.mean(1,keepdims=True)   # centred within event: shifts shares only
        te=~tr
        best=max((A(Y[tr].ravel(),(L[tr]+lam*scc[tr]).ravel()),lam) for lam in (0,.05,.1,.2,.3,.5))
        lam=best[1]
        res.append((A(Y[te].ravel(),L[te].ravel()),A(Y[te].ravel(),(L[te]+lam*scc[te]).ravel()),lam))
    print(PFX,nm,' GBDT global (held-out half) vs + lam*score:',[(round(a,5),round(b,5),l) for a,b,l in res],' mean gain',round(np.mean([b-a for a,b,_ in res]),5))
