import sys; sys.path.insert(0,"work"); from common import *
from scipy.optimize import minimize
C4=C0+4*86400; V=item_vectors(C4)
evs=np.where((e_ts>=C4)&(hc==1))[0]; rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:150000]
rows=rows_of(evs); ri=r_item[rows]; U=user_vectors(evs,V); Vs=V[ri].reshape(-1,10,V.shape[1]); Y=r_click[rows].reshape(-1,10).astype(float)
cos=np.einsum('ek,eik->ei',U,Vs)
# repeat count and recency per row
cnt=np.zeros(len(rows)); rec=np.full(len(rows),1e4)
for k,e in enumerate(evs):
    h=h_item[h_off[e]:h_off[e+1]]; ht=h_ts[h_off[e]:h_off[e+1]]; items=ri[k*10:(k+1)*10]
    for j,it in enumerate(items):
        m=h==it
        if m.any(): cnt[k*10+j]=m.sum(); rec[k*10+j]=(e_ts[e]-ht[m].max())/3600
cnt=cnt.reshape(-1,10); rec=rec.reshape(-1,10); rep=(cnt>0).astype(float)
print("repeat rows:",rep.mean().round(4),"with cnt>=2:",(cnt>=2).mean().round(4))
n=len(Y); k=int(n*0.6)
def nll(w,X,Ys):
    s=X@w; s-=s.max(1,keepdims=True); p=np.exp(s); p/=p.sum(1,keepdims=True); return -np.log((p*Ys).sum(1)+1e-12).mean()
def fit(cols,label):
    X=np.stack(cols,2); r=minimize(lambda w: nll(w,X[:k],Y[:k]),np.zeros(X.shape[2]),method="L-BFGS-B")
    print(f"{label:55s} NLL {nll(r.x,X[k:],Y[k:]):.4f} wAUC {wauc(X[k:]@r.x,Y[k:]):.4f} w={np.round(r.x,2)}",flush=True)
fit((cos,rep),"cos + rep")
fit((cos,rep,rep*cos),"cos + rep + rep*cos")
fit((cos,rep,(cnt>=2).astype(float)),"cos + rep + rep2 (clicked >=2 times)")
fit((cos,rep,np.log1p(cnt)),"cos + rep + log1p(count)")
lr=np.where(rep>0,np.log1p(rec),0)
fit((cos,rep,lr),"cos + rep + rep*log1p(hours since last click)")
fit((cos,rep,rep*(rec<24),rep*(rec>=168)),"cos + rep + rep*(<24h) + rep*(>7d)")
# is the repeat bonus the same for warm-up-only repeats (item clicked before C0) ?
