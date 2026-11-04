#!/usr/bin/env python3
"""jules independent N2 kill test 1: A vs B raw cols (pool va order). A=<moe> B=<control> [R=<random-moe>]"""
import os, numpy as np
from sklearn.metrics import roc_auc_score as AUC
y=np.load('/home/user/cdev/adx/pool_rg/pool_r6_rg.npz')['y_va'].astype(int); N=len(y); E=N//10
L=lambda k: np.load(os.environ[k]).astype(float).ravel()
cols={k:L(k) for k in ('A','B','R') if k in os.environ}
rows=lambda ev:(ev[:,None]*10+np.arange(10)).ravel()
def wauc(s):  # mean within-event AUC over events with 1..9 clicks
    Y=y.reshape(E,10); S=s.reshape(E,10); ok=(Y.sum(1)>0)&(Y.sum(1)<10); a=[]
    for Yi,Si in zip(Y[ok],S[ok]): a.append(AUC(Yi,Si))
    return np.mean(a)
for k,v in cols.items(): print(f"{k}: AUC {AUC(y,v):.6f} within-event {wauc(v):.6f}")
h=np.random.default_rng(0).integers(0,4,E)
for ref in [k for k in ('B','R') if k in cols]:
    d=[AUC(y[rows(np.flatnonzero(h==i))],cols['A'][rows(np.flatnonzero(h==i))])-AUC(y[rows(np.flatnonzero(h==i))],cols[ref][rows(np.flatnonzero(h==i))]) for i in range(4)]
    rng=np.random.default_rng(1); hit=0
    for _ in range(300):
        r=rows(rng.integers(0,E,E)); hit+=AUC(y[r],cols['A'][r])>AUC(y[r],cols[ref][r])
    print(f"A-{ref}: pooled {(AUC(y,cols['A'])-AUC(y,cols[ref]))*1e6:+.1f}e-6 halves [{' '.join(f'{x*1e6:+.0f}' for x in d)}] {sum(x>0 for x in d)}/4 bootP {hit/300:.2f} within-event {(wauc(cols['A'])-wauc(cols[ref]))*1e6:+.1f}e-6")
