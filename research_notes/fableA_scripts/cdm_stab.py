import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
src=open("work/slope.py").read(); exec(src.split("def within_demean")[0])
hc=r_click.reshape(-1,10).sum(1)
ev_idx=np.repeat(np.arange(len(e_ts)),np.diff(h_off)); key_h=np.unique(ev_idx.astype(np.int64)*NI+h_item.astype(np.int64))
def nll(w,Xs,Ys):
    u=Xs@w; u-=u.max(1,keepdims=True); p=np.exp(u); p/=p.sum(1,keepdims=True); return -np.log((p*Ys).sum(1)+1e-12).mean()
def run(cut_day,day_lo,day_hi,label,first_only=False):
    cut=C0+cut_day*86400; V,_=item_vectors(cut)
    m=(e_ts>=C0+day_lo*86400)&(e_ts<C0+day_hi*86400)&(hc==1)
    if first_only:
        order=np.lexsort((e_ts,e_user)); eu=e_user[order]; ok=e_ts[order]>=cut
        first=np.zeros(len(e_ts),bool); seen=set()
        # first event >= cut per user
        idx=order[ok]; u=e_user[idx]; _,fi=np.unique(u,return_index=True); first[idx[fi]]=True; m&=first
    evs=np.where(m)[0]; rng=np.random.default_rng(1); rng.shuffle(evs)
    rows=(evs[:,None]*10+np.arange(10)).ravel(); ri=r_item[rows]
    tc=taste_col(rows,V).reshape(-1,10)
    rep=np.isin(r_ev[rows].astype(np.int64)*NI+ri.astype(np.int64),key_h).astype(float).reshape(-1,10)
    Vs=V[ri].reshape(-1,10,V.shape[1]); G=np.einsum('eik,ejk->eij',Vs,Vs); cdm=(G.sum(2)-1)/9
    A=np.log((np.exp(4*G)*np.exp(4*tc)[:,None,:]*(1-np.eye(10))[None]).sum(2))
    Y=r_click[rows].reshape(-1,10).astype(float); n=len(Y); k=int(n*0.6)
    out=[]
    for cols,nm in [((tc,rep),"base"),((tc,rep,cdm),"+cdm"),((tc,rep,A),"+logA"),((tc,rep,cdm,A),"+both")]:
        X=np.stack(cols,2); res=minimize(lambda w: nll(w,X[:k],Y[:k]),np.zeros(X.shape[2]),method="L-BFGS-B")
        u=X[k:]@res.x; r=rankdata(u,axis=1); wa=(((r*Y[k:]).sum(1)-1)/9).mean(); out.append((nm,round(nll(res.x,X[k:],Y[k:]),4),round(wa,4),np.round(res.x,2)))
    print(f"{label}: n={n}"); [print("   ",o) for o in out]
run(4,4,5,"V<C4, day 4 events")
run(4,5,6,"V<C4, day 5 events")
run(4,6,7,"V<C4, day 6 events")
run(6,6,7,"V<C6, day 6 events")
run(6,6,7,"V<C6, day 6 FIRST events",first_only=True)
run(2,2,3,"V<C2, day 2 events")
run(4,4,7,"V<C4, days 4-6 FIRST events (pool-like)",first_only=True)
