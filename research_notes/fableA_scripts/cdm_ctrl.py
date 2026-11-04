import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
src=open("work/slope.py").read(); exec(src.split("def within_demean")[0])
hc=r_click.reshape(-1,10).sum(1)
C4=C0+4*86400; V,_=item_vectors(C4)
pre=rts<C4; icl=np.bincount(r_item[pre],r_click[pre],minlength=NI); iim=np.bincount(r_item[pre],minlength=NI)
# history clicks < C4 per item (incl warm-up) -> from the click matrix used in SVD: approximate with icl + history
print("mean item vector norm (centering check):",np.linalg.norm(V.mean(0)), "corr(V·meanvec, log clicks):",np.corrcoef(V@ (V.mean(0)/np.linalg.norm(V.mean(0))),np.log1p(icl))[0,1])
Vc=V-V.mean(0); Vc/=np.linalg.norm(Vc,axis=1,keepdims=True)+1e-9
evs=np.where((e_ts>=C4)&(hc==1))[0]; rng=np.random.default_rng(1); rng.shuffle(evs); evs=evs[:100000]
rows=(evs[:,None]*10+np.arange(10)).ravel(); ri=r_item[rows]
ev_idx=np.repeat(np.arange(len(e_ts)),np.diff(h_off)); key_h=np.unique(ev_idx.astype(np.int64)*NI+h_item.astype(np.int64))
rep=np.isin(r_ev[rows].astype(np.int64)*NI+ri.astype(np.int64),key_h).astype(float).reshape(-1,10)
Y=r_click[rows].reshape(-1,10).astype(float); n=len(Y); k=int(n*0.6)
def nll(w,Xs,Ys):
    u=Xs@w; u-=u.max(1,keepdims=True); p=np.exp(u); p/=p.sum(1,keepdims=True); return -np.log((p*Ys).sum(1)+1e-12).mean()
def fit(cols,label):
    X=np.stack(cols,2); res=minimize(lambda w: nll(w,X[:k],Y[:k]),np.zeros(X.shape[2]),method="L-BFGS-B")
    u=X[k:]@res.x; r=rankdata(u,axis=1); wa=(((r*Y[k:]).sum(1)-1)/9).mean(); print(f"{label:55s} NLL {nll(res.x,X[k:],Y[k:]):.4f} wAUC {wa:.4f} w={np.round(res.x,2)}")
lc=np.log1p(icl[ri]).reshape(-1,10); li=np.log1p(iim[ri]).reshape(-1,10); ctr=np.log((icl[ri]+1)/(iim[ri]+20)).reshape(-1,10)
for nm,VV in [("raw V",V),("centered V",Vc)]:
    tc=taste_col(rows,VV).reshape(-1,10); Vs=VV[ri].reshape(-1,10,VV.shape[1]); G=np.einsum('eik,ejk->eij',Vs,Vs); cdm=(G.sum(2)-1)/9
    print(nm,": corr(cdm, log clicks)",np.corrcoef(cdm.ravel(),lc.ravel())[0,1].round(3),"corr(cdm,cos)",np.corrcoef(cdm.ravel(),tc.ravel())[0,1].round(3))
    fit((tc,rep),nm+" cos+rep")
    fit((tc,rep,cdm),nm+" +cdm")
    fit((tc,rep,lc,li),nm+" +lclk+limp")
    fit((tc,rep,lc,li,cdm),nm+" +lclk+limp+cdm")
    fit((tc,rep,lc,li,ctr,cdm),nm+" +lclk+limp+ctr+cdm")
    # cdm computed only over mates, excluding popularity direction: also 'mean cos of mates to USER' control (slate attractiveness is irrelevant in clogit but check)
    mates_u=(tc.sum(1,keepdims=True)-tc)/9; fit((tc,rep,lc,li,cdm,mates_u),nm+" +...+cdm+mates' mean cos to user")
