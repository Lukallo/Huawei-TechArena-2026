import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score
assert (hc[r_ev[::10]]==r_click.reshape(-1,10).sum(1)).all()
n=np.bincount(e_user,minlength=NU); k=np.bincount(e_user,hc,minlength=NU)
for lo in [10,20,40]:
    m=n>=lo; p=k[m]/n[m]; pbar=p.mean(); binom=(pbar*(1-pbar)/n[m]).mean()
    print(f"users n>={lo}: {m.sum()} users, mean rate {pbar:.3f}, var {p.var():.5f}, binomial var {binom:.5f}, excess sd {np.sqrt(max(p.var()-binom,0)):.4f}")
for a,b in [(0,0),(1,2),(3,5),(6,10),(11,19),(20,20)]:
    m=(hl>=a)&(hl<=b); print(f"h_len {a}-{b}: {m.mean():.3f} of events, has-click {hc[m].mean():.3f}")
for a,b in [(1,2),(3,5),(6,10),(11,20),(21,50),(51,999)]:
    m=(n[e_user]>=a)&(n[e_user]<=b); print(f"user events {a}-{b}: {m.mean():.3f}, has-click {hc[m].mean():.3f}")
C4=C0+4*86400; Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; ev=r_ev[rows].reshape(-1,10)[:,0]; yv=hc[ev]
pre=e_ts<C4; n0=np.bincount(e_user[pre],minlength=NU); k0=np.bincount(e_user[pre],hc[pre],minlength=NU)
for a in [1,3,10,30]:
    s=(k0[e_user[ev]]+a*0.63)/(n0[e_user[ev]]+a); print(f"val has-click AUC from user prior rate (a={a}): {roc_auc_score(yv,s):.4f}")
print("val has-click AUC from h_len:",round(roc_auc_score(yv,hl[ev]),4), "from n0:",round(roc_auc_score(yv,n0[e_user[ev]]),4))
for tb in range(4): m=e_tb==tb; print("tb",tb,m.mean().round(3),hc[m].mean().round(4))
order=np.lexsort((e_ts,e_user)); eu=e_user[order]; h=hc[order]; same=eu[1:]==eu[:-1]
print("P(click | prev click)",h[1:][same&(h[:-1]==1)].mean().round(4),"P(click | prev no-click)",h[1:][same&(h[:-1]==0)].mean().round(4))
gap=(e_ts[order][1:]-e_ts[order][:-1])[same]/3600; hh=h[1:][same]
for a,b in [(0,1),(1,3),(3,8),(8,24),(24,72),(72,999)]:
    m=(gap>=a)&(gap<b); print(f"gap {a}-{b}h: {m.mean():.3f}, has-click {hh[m].mean():.3f}")
# first-ever event, empty history
first=np.zeros(len(e_ts),bool); first[order[0]]=True; first[order[1:][~same]]=True
m=first&(hl==0); print("first train event & empty history: n",m.sum(),"has-click",hc[m].mean().round(3))
m=(~first)&(hl==0); print("later event & empty history: n",m.sum(),"has-click",hc[m].mean().round(3))
