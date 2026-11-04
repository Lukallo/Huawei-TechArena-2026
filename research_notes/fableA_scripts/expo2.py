import sys; sys.path.insert(0,"work"); from common import *
from scipy.optimize import minimize
C4=C0+4*86400; V=item_vectors(C4)
# per-user mean vector of SHOWN-not-clicked items in events < C4, and of shown items overall
pre=rts<C4; skip=pre&(r_click==0)
Ssk=np.zeros((NU,V.shape[1])); np.add.at(Ssk,r_user[skip],V[r_item[skip]]); nsk=np.bincount(r_user[skip],minlength=NU)
Usk=Ssk/(np.linalg.norm(Ssk,axis=1,keepdims=True)+1e-9)
evs=np.where((e_ts>=C4)&(hc==1))[0]; rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:120000]
rows=rows_of(evs); ri=r_item[rows]; U=user_vectors(evs,V); Vs=V[ri].reshape(-1,10,V.shape[1]); Y=r_click[rows].reshape(-1,10).astype(float); rep=repeat_flag(rows).reshape(-1,10)
u=e_user[evs]; cos=np.einsum('ek,eik->ei',U,Vs); cs=np.einsum('ek,eik->ei',Usk[u],Vs); ns=nsk[u]
print("corr(U_click, U_skip) per user (n_skip>=50):",np.mean((U*Usk[u]).sum(1)[ns>=50]).round(4), "random pairs:",np.mean((U*Usk[rng.permutation(u)]).sum(1)).round(4))
n=len(Y); k=int(n*0.6)
def nll(w,X,Ys):
    s=X@w; s-=s.max(1,keepdims=True); p=np.exp(s); p/=p.sum(1,keepdims=True); return -np.log((p*Ys).sum(1)+1e-12).mean()
def fit(cols,label,idx=None):
    X=np.stack(cols,2); 
    if idx is None: idx=np.arange(n)
    kk=int(len(idx)*0.6); tr,te=idx[:kk],idx[kk:]
    r=minimize(lambda w: nll(w,X[tr],Y[tr]),np.zeros(X.shape[2]),method="L-BFGS-B")
    print(f"{label:50s} NLL {nll(r.x,X[te],Y[te]):.4f} wAUC {wauc(X[te]@r.x,Y[te]):.4f} w={np.round(r.x,2)}",flush=True)
fit((cos,rep),"cos_click + rep")
fit((cos,rep,cs),"+ cos_skipmean (user's shown-not-clicked items)")
for a,b in [(1,5),(6,12),(13,19),(20,20)]:
    idx=np.where((hl[evs]>=a)&(hl[evs]<=b))[0]; fit((cos,rep,cs),f"  h_len {a}-{b} (n {len(idx)})",idx)
for a,b in [(0,50),(51,150),(151,10**6)]:
    idx=np.where((ns>=a)&(ns<=b))[0]; fit((cos,rep,cs),f"  n_skips {a}-{b} (n {len(idx)})",idx)
