import numpy as np
from scipy.optimize import minimize
from scipy.stats import rankdata
src=open("work/slope.py").read(); exec(src.split("def within_demean")[0])
C4=C0+4*86400; V,_=item_vectors(C4)
hc=r_click.reshape(-1,10).sum(1)
evs=np.where((e_ts>=C4)&(hc==1))[0]; rng=np.random.default_rng(0); rng.shuffle(evs)
rows=(evs[:,None]*10+np.arange(10)).ravel(); ri=r_item[rows]
tc=taste_col(rows,V)
ev_idx=np.repeat(np.arange(len(e_ts)),np.diff(h_off)); key_h=np.unique(ev_idx.astype(np.int64)*NI+h_item.astype(np.int64))
rep=np.isin(r_ev[rows].astype(np.int64)*NI+ri.astype(np.int64),key_h).astype(float)
Vs=V[ri].reshape(-1,10,V.shape[1]); G=np.einsum('eik,ejk->eij',Vs,Vs); cdm=(G.sum(2)-1)/9  # mean cos to slate mates
tcm=tc.reshape(-1,10); 
tb=T["e_tb"][evs]; hl=np.diff(h_off)[evs]
Y=r_click[rows].reshape(-1,10).astype(float); n=len(Y); ntr=int(n*0.6); tr=slice(0,ntr); te=slice(ntr,n)
def nll(w,Xs,Ys):
    u=Xs@w; u-=u.max(1,keepdims=True); p=np.exp(u); p/=p.sum(1,keepdims=True); return -np.log((p*Ys).sum(1)+1e-12).mean()
def fit(X,label):
    res=minimize(lambda w: nll(w,X[tr],Y[tr]), np.zeros(X.shape[2]), method="L-BFGS-B")
    u=X[te]@res.x; r=rankdata(u,axis=1); wa=(((r*Y[te]).sum(1)-1)/9).mean()
    print(f"{label:45s} test NLL {nll(res.x,X[te],Y[te]):.5f} within-AUC {wa:.4f} w={np.round(res.x,3)}"); return res.x
base=np.stack([tcm,rep.reshape(-1,10)],2)
fit(base,"cos+rep")
# 2. shape of utility in cos: piecewise linear basis (hinges)
knots=np.quantile(tc,[0.1,0.3,0.5,0.7,0.9]); print("cos knots",np.round(knots,3), "cos sd",tc.std().round(3))
H=np.stack([tcm]+[np.maximum(tcm-k,0) for k in knots]+[rep.reshape(-1,10)],2)
w=fit(H,"hinge cos (slopes add up)"); print("   slope per segment:",np.round(np.cumsum(w[:6]),2))
# quadratic
fit(np.stack([tcm,tcm**2,rep.reshape(-1,10)],2),"cos+cos^2+rep")
# 4. slate-mate similarity
fit(np.stack([tcm,rep.reshape(-1,10),cdm],2),"cos+rep+cdm(mean cos to slate mates)")
fit(np.stack([tcm,rep.reshape(-1,10),cdm,cdm*tcm],2),"cos+rep+cdm+cdm*cos")
# max cos to slate mates
mx=np.where(np.eye(10,dtype=bool)[None],-1,G).max(2); fit(np.stack([tcm,rep.reshape(-1,10),mx],2),"cos+rep+max cos to a slate mate")
# 6. time-bucket interaction with cos
TB=np.stack([tcm*(tb==k)[:,None] for k in range(4)]+[rep.reshape(-1,10)],2); fit(TB,"cos x time_bucket + rep")
# h_len interaction (apparent beta by history length)
for a,b in [(1,5),(6,12),(13,19),(20,20)]:
    m=(hl>=a)&(hl<=b); Xs=base[m]; Ys=Y[m]; k=int(len(Ys)*0.6)
    res=minimize(lambda w: nll(w,Xs[:k],Ys[:k]),np.zeros(2),method="L-BFGS-B"); print(f"  h_len {a}-{b}: n {m.sum()} beta {res.x[0]:.2f} rep {res.x[1]:.2f}")
# repeat: by number of times in history and recency
