import sys; sys.path.insert(0,"work"); from common import *
from scipy.optimize import minimize
M=48
def run(cut_day,lo,hi,label,nmax=120000):
    cut=C0+cut_day*86400; V=item_vectors(cut); Zn=np.random.default_rng(5).standard_normal((M,V.shape[1]))
    evs=np.where((e_ts>=C0+lo*86400)&(e_ts<C0+hi*86400)&(hc==1))[0]; rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:nmax]
    rows=rows_of(evs); ri=r_item[rows]; U=user_vectors(evs,V); Vs=V[ri].reshape(-1,10,V.shape[1]); Y=r_click[rows].reshape(-1,10).astype(float); rep=repeat_flag(rows).reshape(-1,10)
    n=len(Y); k=int(n*0.6); tr=slice(0,k); te=slice(k,n)
    def probs(beta,sigma,g,sl):
        out=np.zeros(Vs[sl].shape[:2])
        for z in Zn:
            ue=U[sl]+sigma*z; ue/=np.linalg.norm(ue,axis=1,keepdims=True)+1e-9
            s=beta*np.einsum('ek,eik->ei',ue,Vs[sl])+g*rep[sl]; s-=s.max(1,keepdims=True); p=np.exp(s); p/=p.sum(1,keepdims=True); out+=p
        return out/M
    def mnll(x,sigma,sl): p=probs(x[0],sigma,x[1],sl); return -np.log((p*Y[sl]).sum(1)+1e-12).mean()
    res=[]
    for sigma in [0.0,0.1,0.15,0.2,0.25,0.3,0.4]:
        r=minimize(lambda x: mnll(x,sigma,tr),np.array([3.0,1.0]),method="Nelder-Mead",options=dict(xatol=1e-2,fatol=1e-5,maxiter=120))
        v=mnll(r.x,sigma,te); res.append((sigma,round(v,5),np.round(r.x,2)))
        print(f"{label}: sigma {sigma:.2f} test NLL {v:.5f} beta,rep {np.round(r.x,2)}",flush=True)
    best=min(res,key=lambda t:t[1]); print(f"{label}: n {n} BEST sigma {best[0]} (NLL gain vs 0: {res[0][1]-best[1]:.5f})",flush=True)
run(3,3,4,"PRE-VAL V<C3, events in [C3,C4)")
run(2,2,3,"PRE-VAL V<C2, events in [C2,C3)")
