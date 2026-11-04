import sys; sys.path.insert(0,"work"); from common import *
from scipy.optimize import minimize
C4=C0+4*86400; V=item_vectors(C4)
evs=np.where((e_ts>=C4)&(hc==1))[0]; rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:120000]
rows=rows_of(evs); ri=r_item[rows]; assert (r_ev[rows]==np.repeat(evs,10)).all()
U=user_vectors(evs,V); Vs=V[ri].reshape(-1,10,V.shape[1]); Y=r_click[rows].reshape(-1,10).astype(float)
rep=repeat_flag(rows).reshape(-1,10); cos=np.einsum('ek,eik->ei',U,Vs)
G=np.einsum('eik,ejk->eij',Vs,Vs); cdm=(G.sum(2)-1)/9
n=len(Y); k=int(n*0.6); tr=slice(0,k); te=slice(k,n)
def clogit(cols,label,sl_tr=tr,sl_te=te):
    X=np.stack(cols,2)
    def nll(w,Xs,Ys):
        u=Xs@w; u-=u.max(1,keepdims=True); p=np.exp(u); p/=p.sum(1,keepdims=True); return -np.log((p*Ys).sum(1)+1e-12).mean()
    res=minimize(lambda w: nll(w,X[sl_tr],Y[sl_tr]),np.zeros(X.shape[2]),method="L-BFGS-B")
    print(f"{label:50s} NLL {nll(res.x,X[sl_te],Y[sl_te]):.4f} wAUC {wauc(X[sl_te]@res.x,Y[sl_te]):.4f} w={np.round(res.x,2)}",flush=True); return res.x
print("events",n)
clogit((cos,rep),"clogit cos+rep (centered V)")
clogit((cos,rep,cdm),"clogit +cdm")
hlen=hl[evs]; tb=e_tb[evs]
for a,b in [(1,5),(6,12),(13,19),(20,20)]:
    m=(hlen>=a)&(hlen<=b); idx=np.where(m)[0]; kk=int(len(idx)*0.6); clogit((cos,rep),f"  h_len {a}-{b} (n {m.sum()})",idx[:kk],idx[kk:])
clogit(tuple(cos*(tb==t)[:,None] for t in range(4))+(rep,),"cos x time_bucket")
# in-window click count per user before C4 as evidence
pre=e_ts<C4; ucl=np.bincount(e_user[pre],hc[pre],minlength=NU); evid=ucl[e_user[evs]]+hlen
# mixed logit
M=48; Zn=np.random.default_rng(5).standard_normal((M,V.shape[1]))
def probs(beta,sigma,g_rep,sl):
    Uu=U[sl]; Vv=Vs[sl]; out=np.zeros(Vv.shape[:2])
    for z in Zn:
        ue=Uu+sigma*z; ue/=np.linalg.norm(ue,axis=1,keepdims=True)+1e-9
        s=beta*np.einsum('ek,eik->ei',ue,Vv)+g_rep*rep[sl]; s-=s.max(1,keepdims=True); p=np.exp(s); p/=p.sum(1,keepdims=True); out+=p
    return out/M
def mnll(x,sigma,sl): p=probs(x[0],sigma,x[1],sl); return -np.log((p*Y[sl]).sum(1)+1e-12).mean()
for sigma in [0.0,0.2,0.4,0.6,0.8,1.0,1.3]:
    res=minimize(lambda x: mnll(x,sigma,tr),np.array([3.0,1.0]),method="Nelder-Mead",options=dict(xatol=1e-2,fatol=1e-5,maxiter=120))
    p=probs(res.x[0],sigma,res.x[1],te)
    print(f"mixed sigma={sigma:.1f}: test NLL {-np.log((p*Y[te]).sum(1)+1e-12).mean():.5f} wAUC {wauc(p,Y[te]):.4f} beta,rep={np.round(res.x,2)}",flush=True)
# sigma by evidence bin (fit beta,sigma jointly by grid on sigma)
for a,b in [(0,10),(11,25),(26,50),(51,10**6)]:
    idx=np.where((evid>=a)&(evid<=b))[0][:30000]; kk=int(len(idx)*0.6); best=None
    for sigma in [0.0,0.3,0.6,0.9,1.2]:
        res=minimize(lambda x: mnll(x,sigma,idx[:kk]),np.array([3.0,1.0]),method="Nelder-Mead",options=dict(xatol=2e-2,fatol=2e-5,maxiter=80))
        p=probs(res.x[0],sigma,res.x[1],idx[kk:]); v=-np.log((p*Y[idx[kk:]]).sum(1)+1e-12).mean()
        if best is None or v<best[0]: best=(v,sigma,res.x)
    print(f"evidence {a}-{b} (n {len(idx)}): best sigma {best[1]} beta {best[2][0]:.2f} test NLL {best[0]:.4f}",flush=True)
