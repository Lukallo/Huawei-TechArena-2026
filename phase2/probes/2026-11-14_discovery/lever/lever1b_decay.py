"""Lever 1b: time-decayed smoothed CTR. Grid (tau, prior n), horizons, permuted-time control, paired top-K held-out lift."""
import numpy as np, pandas as pd
from common import *
f,c,items,_=load(0.8)
n=len(items); rng=np.random.default_rng(0)
D6=1736121600; DAY=86400   # 2025-01-06 00:00 UTC
def ctr(tr, tend, tau=None, pn=20, ts=None):
    ts=tr.timestamp.values if ts is None else ts
    w=np.ones(len(tr)) if tau is None else np.exp(-(tend-ts)/(tau*3600))
    imp=np.bincount(tr.i,weights=w,minlength=n); clk=np.bincount(tr.i,weights=w*tr.clicked.values,minlength=n)
    g=clk.sum()/imp.sum()
    return (clk+pn*g)/(imp+pn)
def run(name, fit_end, te_lo, te_hi, grid):
    tr=f[f.timestamp<fit_end]; te=f[(f.timestamp>=te_lo)&(f.timestamp<te_hi)]
    sl=slates(te)
    base=ctr(tr,fit_end); a0,u0,us=eval_scores(base,sl,rng)
    print(f"\n== {name}: fit < {pd.to_datetime(fit_end,unit='s')}, test [{pd.to_datetime(te_lo,unit='s')}, {pd.to_datetime(te_hi,unit='s')}) clicked slates {len(sl)}; base ctr_n20 acc {a0.mean():.4f} auc {np.nanmean(u0):.4f}")
    for tau,pn in grid:
        s=ctr(tr,fit_end,tau,pn); a,u,_=eval_scores(s,sl,rng)
        da,sa=boot_diff(a,a0,us); du,su=boot_diff(u,u0,us)
        print(f"  tau={str(tau):>5s}h n={pn:4d}  d_acc {da:+.4f} ({sa:.4f})  d_auc {du:+.4f} ({su:.4f})")
    # control: decay weights with permuted timestamps (tau=48,n=20)
    for r in range(3):
        s=ctr(tr,fit_end,48,20,ts=rng.permutation(tr.timestamp.values)); a,u,_=eval_scores(s,sl,rng)
        da,sa=boot_diff(a,a0,us); du,su=boot_diff(u,u0,us)
        print(f"  CONTROL permuted-time tau=48 #{r}  d_acc {da:+.4f} ({sa:.4f})  d_auc {du:+.4f} ({su:.4f})")
    return tr,te
grid=[(None,50),(None,100),(24,20),(36,20),(48,20),(72,20),(96,20),(48,10),(48,50),(48,100),(72,50)]
# A: standard 80/20 split
f_ev=f.groupby('event_id').timestamp.first(); cut=np.quantile(f_ev.values,0.8)
tr,te=run("A 80/20",cut,cut,D6+3*DAY,grid)
# B: horizon 0-1 day (fit days 6-7, test day 8)
run("B fit 6-7, test 8",D6+2*DAY,D6+2*DAY,D6+3*DAY,grid)
# C: horizon 1-2 days (fit day 6 only, test day 8)
run("C fit 6, test 8 (gap 1 day)",D6+DAY,D6+2*DAY,D6+3*DAY,[(None,50),(24,20),(48,20),(72,20)])
# paired top-K held-out lift (#73 metric) on split B
tr=f[f.timestamp<D6+2*DAY]; te=f[f.timestamp>=D6+2*DAY]
cs=te[te.groupby('event_id').clicked.transform('sum')>0]
k=cs.groupby('event_id').i.transform('size').values
uq,inv=np.unique(cs.u.values,return_inverse=True)
B=400; W=[np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq)) for _ in range(B)]
pop=np.bincount(tr.i,weights=tr.clicked,minlength=n)+1e-6*np.bincount(tr.i,minlength=n)
S={'pop(cold path)':pop,'ctr_n20':ctr(tr,D6+2*DAY),'dctr48_n20':ctr(tr,D6+2*DAY,48,20),'dctr48_n50':ctr(tr,D6+2*DAY,48,50)}
def per_user(s,K):
    top=np.argsort(-s)[:K]; m=np.isin(cs.i.values,top)
    return np.bincount(inv,weights=cs.clicked.values*m,minlength=len(uq)), np.bincount(inv,weights=m/k,minlength=len(uq))
print("\n== split B: held-out lift of top-K (wins / equal-strength expected wins), paired user bootstrap vs pop")
for K in (5,20,50,100):
    w0,e0=per_user(S['pop(cold path)'],K)
    for nm,s in S.items():
        w,e=per_user(s,K); pt=w.sum()/e.sum()
        d=[(x*w).sum()/(x*e).sum()-(x*w0).sum()/(x*e0).sum() for x in W]
        print(f"  K={K:3d} {nm:16s} lift {pt:.3f}  diff vs pop {pt-w0.sum()/e0.sum():+.3f} ({np.std(d):.3f})  n_app {int(np.isin(cs.i.values,np.argsort(-s)[:K]).sum())}")
