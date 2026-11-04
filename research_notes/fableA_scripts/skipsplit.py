import sys; sys.path.insert(0,"work"); from common import *
from scipy.optimize import minimize
C4=C0+4*86400; V=item_vectors(C4)
pre=rts<C4; hc_row=hc[r_ev]  # has-click of the row's event
sk_c=pre&(r_click==0)&(hc_row==1); sk_n=pre&(hc_row==0)
def umean(mask):
    S=np.zeros((NU,V.shape[1])); np.add.at(S,r_user[mask],V[r_item[mask]]); n=np.bincount(r_user[mask],minlength=NU)
    return S/(np.linalg.norm(S,axis=1,keepdims=True)+1e-9), n
Uc,nc=umean(sk_c); Un,nn=umean(sk_n)
evs=np.where((e_ts>=C4)&(hc==1))[0]; rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:120000]
rows=rows_of(evs); ri=r_item[rows]; U=user_vectors(evs,V); Vs=V[ri].reshape(-1,10,V.shape[1]); Y=r_click[rows].reshape(-1,10).astype(float); rep=repeat_flag(rows).reshape(-1,10)
u=e_user[evs]; cos=np.einsum('ek,eik->ei',U,Vs); cc=np.einsum('ek,eik->ei',Uc[u],Vs); cn=np.einsum('ek,eik->ei',Un[u],Vs)
print("mean skips/user: clicked-event skips",nc[u].mean().round(1),"no-click-event skips",nn[u].mean().round(1))
print("corr with click-Rocchio: skip(clicked ev) mean",np.mean((U*Uc[u]).sum(1)[nc[u]>=30]).round(4)," skip(no-click ev) mean",np.mean((U*Un[u]).sum(1)[nn[u]>=30]).round(4))
n=len(Y); k=int(n*0.6)
def nll(w,X,Ys):
    s=X@w; s-=s.max(1,keepdims=True); p=np.exp(s); p/=p.sum(1,keepdims=True); return -np.log((p*Ys).sum(1)+1e-12).mean()
def fit(cols,label,idx=None):
    X=np.stack(cols,2); idx=np.arange(n) if idx is None else idx; kk=int(len(idx)*0.6); tr,te=idx[:kk],idx[kk:]
    r=minimize(lambda w: nll(w,X[tr],Y[tr]),np.zeros(X.shape[2]),method="L-BFGS-B"); print(f"{label:60s} NLL {nll(r.x,X[te],Y[te]):.4f} wAUC {wauc(X[te]@r.x,Y[te]):.4f} w={np.round(r.x,2)}",flush=True)
fit((cos,rep),"cos + rep")
fit((cos,rep,cc),"+ cos to skip-mean of CLICKED events")
fit((cos,rep,cn),"+ cos to skip-mean of NO-CLICK events")
fit((cos,rep,cc,cn),"+ both")
idx=np.where((nc[u]>=60)&(nn[u]>=60))[0]; fit((cos,rep,cc,cn),"+ both, users with >=60 skips of each kind",idx)
# weight by count: unnormalised sums scaled per skip (per-skip evidence weight)
Sc=np.zeros((NU,V.shape[1])); np.add.at(Sc,r_user[sk_c],V[r_item[sk_c]]); Sn=np.zeros((NU,V.shape[1])); np.add.at(Sn,r_user[sk_n],V[r_item[sk_n]])
Sk=np.zeros((NU,V.shape[1])); m=(r_click==1)&pre; np.add.at(Sk,r_user[m],V[r_item[m]])
fit((np.einsum('ek,eik->ei',Sk[u],Vs),rep,np.einsum('ek,eik->ei',Sc[u],Vs),np.einsum('ek,eik->ei',Sn[u],Vs)),"per-event SUM form: in-window clicks, skips(clicked ev), skips(no-click ev)")
