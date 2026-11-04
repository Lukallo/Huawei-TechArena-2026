import sys; sys.path.insert(0,"work"); from common import *
from scipy.optimize import minimize
C4=C0+4*86400; V=item_vectors(C4)
evs=np.where((e_ts>=C4)&(hc==1)&(hl==20))[0]; rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:100000]
rows=rows_of(evs); ri=r_item[rows]; Vs=V[ri].reshape(-1,10,V.shape[1]); Y=r_click[rows].reshape(-1,10).astype(float); rep=repeat_flag(rows).reshape(-1,10)
# per-event Rocchio by age bucket of the history click (hours before event)
edges=[0,6,24,72,168,24*30,1e9]; nb=len(edges)-1
U=np.zeros((len(evs),nb,V.shape[1])); cnt=np.zeros((len(evs),nb))
for k,e in enumerate(evs):
    h=h_item[h_off[e]:h_off[e+1]]; age=(e_ts[e]-h_ts[h_off[e]:h_off[e+1]])/3600
    b=np.searchsorted(edges,age,side="right")-1
    np.add.at(U[k],b,V[h]); np.add.at(cnt[k],b,1)
print("history clicks per age bucket (mean count):",dict(zip([f"{edges[i]}-{edges[i+1]}h" for i in range(nb)],np.round(cnt.mean(0),2))))
# unnormalised sums (so the weight per click is comparable): cos_b = U_b · v  (sum over clicks in bucket)
S=np.einsum('ebk,eik->ebi',U,Vs)  # e, bucket, item
def nll(w,X,Ys):
    u=np.einsum('ebi,b->ei',X,w[:-1])+w[-1]*rep[:len(X)] if False else None
def fit(Xb,label):
    n=len(Y); k=int(n*0.6)
    def f(w,sl):
        u=np.einsum('ebi,b->ei',Xb[sl],w[:-1])+w[-1]*rep[sl]; u-=u.max(1,keepdims=True); p=np.exp(u); p/=p.sum(1,keepdims=True); return -np.log((p*Y[sl]).sum(1)+1e-12).mean()
    res=minimize(lambda w: f(w,slice(0,k)),np.r_[np.full(Xb.shape[1],0.3),1.0],method="L-BFGS-B")
    u=np.einsum('ebi,b->ei',Xb[k:],res.x[:-1])+res.x[-1]*rep[k:]
    print(f"{label}: test NLL {f(res.x,slice(k,n)):.4f} wAUC {wauc(u,Y[k:]):.4f} per-click weight by age bucket {np.round(res.x[:-1],3)} rep {res.x[-1]:.2f}")
fit(S,"per-click weight by age (sum form)")
# normalised Rocchio of all 20 as control
Uall=U.sum(1); Uall/=np.linalg.norm(Uall,axis=1,keepdims=True)+1e-9; Sall=np.einsum('ek,eik->ei',Uall,Vs)[:,None,:]
fit(Sall,"single Rocchio(20) control")
# position-in-history weights: oldest..newest (20 slots)
U2=np.zeros((len(evs),20,V.shape[1]))
for k,e in enumerate(evs): U2[k]=V[h_item[h_off[e]:h_off[e+1]]]
S2=np.einsum('esk,eik->esi',U2,Vs); fit(S2,"per-click weight by history position (0=oldest)")
# in-window clicks of this user before the event but not in the 20-history? (history already includes them) -- skip
