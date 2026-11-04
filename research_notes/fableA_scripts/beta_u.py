import sys; sys.path.insert(0,"work"); from common import *
from scipy.optimize import minimize
C4=C0+4*86400; V=item_vectors(C4)
evs=np.where((e_ts>=C4)&(hc==1)&(hl==20))[0]; rng=np.random.default_rng(0); rng.shuffle(evs); evs=evs[:120000]
rows=rows_of(evs); ri=r_item[rows]; U=user_vectors(evs,V); Vs=V[ri].reshape(-1,10,V.shape[1]); Y=r_click[rows].reshape(-1,10).astype(float); rep=repeat_flag(rows).reshape(-1,10)
cos=np.einsum('ek,eik->ei',U,Vs); u=e_user[evs]
pre=e_ts<C4; n0=np.bincount(e_user[pre],minlength=NU); k0=np.bincount(e_user[pre],hc[pre],minlength=NU)
act=n0[u]/4; rate=(k0[u]+3)/(n0[u]+5)
# history span (days covered by the 20 clicks) = click density proxy
span=np.array([(h_ts[h_off[e+1]-1]-h_ts[h_off[e]])/86400 for e in evs])
def nll(w,X,Ys):
    s=X@w; s-=s.max(1,keepdims=True); p=np.exp(s); p/=p.sum(1,keepdims=True); return -np.log((p*Ys).sum(1)+1e-12).mean()
def fit(idx,label):
    X=np.stack((cos,rep),2); kk=int(len(idx)*0.6); tr,te=idx[:kk],idx[kk:]
    r=minimize(lambda w: nll(w,X[tr],Y[tr]),np.zeros(2),method="L-BFGS-B"); print(f"{label:45s} n {len(idx):6d} beta {r.x[0]:.2f} rep {r.x[1]:.2f} wAUC {wauc(X[te]@r.x,Y[te]):.4f}",flush=True)
print("all h_len=20 events"); fit(np.arange(len(evs)),"all")
for q in [(0,0.33),(0.33,0.67),(0.67,1.01)]:
    lo,hi=np.quantile(act,q[0]),np.quantile(act,min(q[1],1)); idx=np.where((act>=lo)&(act<=hi))[0]; fit(idx,f"activity tercile {q} ({lo:.2f}-{hi:.2f} ev/day)")
for q in [(0,0.33),(0.33,0.67),(0.67,1.01)]:
    lo,hi=np.quantile(rate,q[0]),np.quantile(rate,min(q[1],1)); idx=np.where((rate>=lo)&(rate<=hi))[0]; fit(idx,f"has-click-rate tercile ({lo:.2f}-{hi:.2f})")
for q in [(0,0.33),(0.33,0.67),(0.67,1.01)]:
    lo,hi=np.quantile(span,q[0]),np.quantile(span,min(q[1],1)); idx=np.where((span>=lo)&(span<=hi))[0]; fit(idx,f"20-click span tercile ({lo:.1f}-{hi:.1f} days)")
# taste coherence of the history (resultant length of the 20 unit vectors): sharp users?
R=np.array([np.linalg.norm(V[h_item[h_off[e]:h_off[e+1]]].mean(0)) for e in evs])
for q in [(0,0.33),(0.33,0.67),(0.67,1.01)]:
    lo,hi=np.quantile(R,q[0]),np.quantile(R,min(q[1],1)); idx=np.where((R>=lo)&(R<=hi))[0]; fit(idx,f"history coherence tercile ({lo:.2f}-{hi:.2f})")
