#!/usr/bin/env python3
"""jules independent STACK-2 val gate (own code). COL=<va.npy> [COL2 for MoE-vs-bag]."""
import os, numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
pr=lambda x: norm.ppf((rankdata(x)-0.5)/len(x))
def zt(v):
    lo,hi=np.percentile(v,[0.1,99.9]); v=np.clip(v,lo,hi); return (v-v.mean())/v.std()
y=np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['y_va'].astype(int); N=len(y); E=N//10
B=np.load('/home/user/work/srs5/jules_B_va.npy').astype(float); PB=pr(B)
zS=zt(np.load('/home/user/work/n2/srs/data/r8/d6/lev3/lev3_SRS10c_va.npy').astype(float).ravel())
BASE=PB+0.79*0.015*zS
zN=zt(np.load(os.environ['COL']).astype(float).ravel()); assert len(zN)==N
WD=np.load('/home/user/work/p10/vincent_delayw_va.npy').astype(float).ravel(); WA=np.load('/home/user/work/p10/butch_actw4d_fine_va.npy').astype(float).ravel()
print(f"pr(B) {AUC(y,PB):.6f} base {AUC(y,BASE):.6f} corr(new,SRS10c) {np.corrcoef(zN,zS)[0,1]:.4f} newAUC {AUC(y,zN):.6f}")
G=np.round(np.arange(0,0.0501,0.0025),4); rows=lambda ev:(ev[:,None]*10+np.arange(10)).ravel()
fold=np.random.default_rng(0).integers(0,8,E)
for arm,A0 in (('ADD',BASE),('SWAP',BASE-0.79*0.015*zS)):
    dl,gs=[],[]
    for f in range(8):
        tr,te=rows(np.flatnonzero(fold!=f)),rows(np.flatnonzero(fold==f)); b=AUC(y[tr],BASE[tr])
        g=max(G,key=lambda g:AUC(y[tr],A0[tr]+0.79*g*zN[tr])-b); gs.append(g)
        dl.append(AUC(y[te],A0[te]+0.79*g*zN[te])-AUC(y[te],BASE[te]))
    gm=float(np.median(gs)); S=A0+0.79*gm*zN; d=AUC(y,S)-AUC(y,BASE)
    # event bootstrap P at median g
    rng=np.random.default_rng(1); hits=0
    for _ in range(300):
        ev=rng.integers(0,E,E); r=rows(ev); hits+=AUC(y[r],S[r])>AUC(y[r],BASE[r])
    perm=(np.argsort(np.random.default_rng(3).random((E,10)),1)+(np.arange(E)*10)[:,None]).ravel()
    cost=AUC(y,BASE)-AUC(y,BASE+(S-BASE)[perm])
    dw=AUC(y,S,sample_weight=WD)-AUC(y,BASE,sample_weight=WD); da=AUC(y,S,sample_weight=WA)-AUC(y,BASE,sample_weight=WA)
    print(f"{arm}: CV mean {np.mean(dl)*1e6:+.1f}e-6 [{' '.join(f'{x*1e6:+.0f}' for x in dl)}] {sum(x>0 for x in dl)}/8 g {gs} | med g {gm}: {d*1e6:+.1f} delayW {dw*1e6:+.1f} actW {da*1e6:+.1f} bootP {hits/300:.2f} shuffle-cost {cost*1e6:+.1f}")
