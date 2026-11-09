"""Perplexity hypothesis: per-user choice temperature beta_u. FALSIFICATION TEST FIRST.
If beta_u heterogeneity is real, each user's 'sharpness statistic' is stable across two disjoint halves of
their clicked events. If the generator has a global beta, split halves are uncorrelated -> skip the idea."""
import sys, numpy as np
from scipy.stats import pearsonr
sys.argv = sys.argv[:1]
import sph_user_exp as SU
X, P, Vs = SU.X, SU.P, SU.Vs          # day-6 sphere vectors, taste machinery
c = X.c
# user taste direction (Rocchio, skip-aware), per user
lu, li = X.lu, X.li
Qa = np.zeros((P.NU, 8), np.float32); np.add.at(Qa, lu, Vs[li]); Qa /= np.maximum(np.bincount(lu, minlength=P.NU)[:,None],1)
m = (SU.T["r_ts"] < c) & (SU.T["r_click"]==0) if "r_ts" in SU.T else None
import taste_exp as TE
T = TE.T; T_rts = T["e_ts"][T["r_ev"]]
msk = (T_rts < c) & (T["r_click"]==0); su,si = T["r_user"][msk], T["r_item"][msk]
ns = np.bincount(su, minlength=P.NU)[:,None]
Qb = np.zeros((P.NU,8),np.float32); np.add.at(Qb,su,Vs[si]); Qb/=np.maximum(ns,1)
Ud = Qa - 0.8*(ns/(ns+50))*Qb; Ud /= np.linalg.norm(Ud,axis=1,keepdims=True)+1e-9
# clicked training events before c: per event, sharpness = s_chosen - logmeanexp(s_others)
o=np.argsort(T["r_ev"],kind="stable"); C=T["r_item"][o].reshape(-1,10); Yb=T["r_click"][o].reshape(-1,10)
evmask=(T["e_ts"]<c)&(Yb.max(1)==1); evs=np.where(evmask)[0]
eu=T["e_user"][evs]; Ce=C[evs]; chosen=Yb[evs].argmax(1)
S=np.einsum("ed,ekd->ek",Ud[eu],Vs[Ce])                    # structural taste scores (unit u, unit v)
sc=S[np.arange(len(evs)),chosen]
others=S.copy(); others[np.arange(len(evs)),chosen]=-np.inf
lme=np.log(np.exp(others-others.max(1,keepdims=True)).sum(1)+1e-12)+others.max(1)-np.log(9)
sharp=sc-lme                                               # per-event sharpness statistic
print(f"clicked training events: {len(evs):,}; sharpness mean {sharp.mean():.3f} std {sharp.std():.3f}",flush=True)
# split each user's events into two halves, average sharpness in each, correlate across users with >=6 events
rng=np.random.default_rng(0); order=np.argsort(eu,kind="stable"); eu_s,sh_s=eu[order],sharp[order]
bnd=np.r_[0,np.flatnonzero(np.diff(eu_s))+1,len(eu_s)]
h1,h2,nev,uids=[],[],[],[]
for a,b in zip(bnd[:-1],bnd[1:]):
    n=b-a
    if n<6: continue
    idx=rng.permutation(n); half=n//2
    h1.append(sh_s[a:b][idx[:half]].mean()); h2.append(sh_s[a:b][idx[half:]].mean()); nev.append(n); uids.append(eu_s[a])
h1,h2,nev=np.array(h1),np.array(h2),np.array(nev)
r,_=pearsonr(h1,h2)
# compare to a null: shuffle sharpness across events within the split (destroys user structure)
sh_shuf=rng.permutation(sharp)[order]
n1,n2=[],[]
for a,b in zip(bnd[:-1],bnd[1:]):
    n=b-a
    if n<6: continue
    idx=rng.permutation(n); half=n//2; n1.append(sh_shuf[a:b][idx[:half]].mean()); n2.append(sh_shuf[a:b][idx[half:]].mean())
rn,_=pearsonr(np.array(n1),np.array(n2))
print(f"users with >=6 clicked events: {len(h1):,}")
print(f"SPLIT-HALF CORRELATION of per-user sharpness: {r:+.4f}   (null/shuffled: {rn:+.4f})")
print(f"  -> {'HETEROGENEOUS beta_u likely REAL, pursue' if r-rn>0.05 else 'consistent with GLOBAL beta, skip'}")
# does user sharpness predict their has-click rate? (if beta_u real, sharper users click more)
allmask=T["e_ts"]<c; hc=np.bincount(T["r_user"][allmask],weights=(np.bincount(T["r_ev"],weights=T["r_click"],minlength=len(T["e_ts"]))>0)[allmask].astype(float),minlength=P.NU)
nevu=np.bincount(T["r_user"][allmask][::10] if False else T["e_user"][np.where(T["e_ts"]<c)[0]],minlength=P.NU)
usharp=np.full(P.NU,np.nan); 
for u,val in zip(uids,(h1+h2)/2): usharp[u]=val
ok=~np.isnan(usharp)&(nevu>0)
rr,_=pearsonr(usharp[ok],(hc[ok]/np.maximum(nevu[ok],1)))
print(f"corr(user sharpness, user has-click rate): {rr:+.4f}")
