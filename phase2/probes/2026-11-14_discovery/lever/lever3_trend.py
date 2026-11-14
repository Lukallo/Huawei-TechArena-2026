"""Lever 3: per-item trend extrapolation (short-minus-long decayed CTR) on top of dctr48; horizons B (0-1 day) and
C (1-2 day gap). Plus held-out CTR of top-K items (#73 metric) for pop / ctr / dctr, paired user bootstrap."""
import numpy as np, pandas as pd
from common import *
f,c,items,_=load(0.8); n=len(items); rng=np.random.default_rng(0)
D6=1736121600; DAY=86400
def ctr(tr,FE,tau=None,pn=20):
    w=np.ones(len(tr)) if tau is None else np.exp(-(FE-tr.timestamp.values)/(tau*3600))
    imp=np.bincount(tr.i,weights=w,minlength=n); clk=np.bincount(tr.i,weights=w*tr.clicked.values,minlength=n)
    g=clk.sum()/imp.sum(); return (clk+pn*g)/(imp+pn), g
for name,FE,lo in (("B fit 6-7 test 8",D6+2*DAY,D6+2*DAY),("C fit 6 test 8",D6+DAY,D6+2*DAY)):
    tr=f[f.timestamp<FE]; te=f[f.timestamp>=lo]; sl=slates(te)
    d48,g=ctr(tr,FE,48); d12,_=ctr(tr,FE,12,20); d96,_=ctr(tr,FE,96,20)
    a0,u0,us=eval_scores(d48,sl,rng)
    print(f"\n== {name}: base dctr48 acc {a0.mean():.4f} auc {np.nanmean(u0):.4f}")
    L=lambda p: np.log(p/(1-p))
    for b in (0.25,0.5,1.0):
        s=L(d48)+b*(L(d12)-L(d96)); a,u,_=eval_scores(s,sl,rng)
        print(f"  trend b={b}: d_acc {boot_diff(a,a0,us)[0]:+.4f}({boot_diff(a,a0,us)[1]:.4f}) d_auc {boot_diff(u,u0,us)[0]:+.4f}({boot_diff(u,u0,us)[1]:.4f})")
    # held-out CTR of top-K
    uq,inv=np.unique(te.u.values,return_inverse=True)
    W=[np.bincount(rng.integers(0,len(uq),len(uq)),minlength=len(uq)) for _ in range(300)]
    pop=np.bincount(tr.i,weights=tr.clicked,minlength=n)+1e-6*np.bincount(tr.i,minlength=n)
    c20,_=ctr(tr,FE); d48n50,_=ctr(tr,FE,48,50); c100,_=ctr(tr,FE,None,100)
    S={'pop':pop,'ctr_n20':c20,'ctr_n100':c100,'dctr48_n20':d48,'dctr48_n50':d48n50}
    def pu(s,K):
        m=np.isin(te.i.values,np.argsort(-s)[:K])
        return np.bincount(inv,weights=te.clicked.values*m,minlength=len(uq)),np.bincount(inv,weights=m,minlength=len(uq))
    for K in (10,30,100):
        c0,i0=pu(pop,K); r0=c0.sum()/i0.sum()
        for k,s in S.items():
            cc,ii=pu(s,K); r=cc.sum()/ii.sum()
            d=[(x*cc).sum()/(x*ii).sum()-(x*c0).sum()/(x*i0).sum() for x in W]
            print(f"  K={K:3d} {k:11s} held-out CTR {r:.4f} (imps {int(ii.sum())})  vs pop {r-r0:+.4f} ({np.std(d):.4f})")
    print(f"  held-out base CTR {te.clicked.mean():.4f}")
