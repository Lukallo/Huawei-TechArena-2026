"""Lever 1: item-strength estimators (shrinkage, day-normalised CTR, conditional win rate, conditional logit, decay).
Fit on first 80% by time, test on last 20% clicked slates. Also top-K held-out win rate (argmax-over-catalogue proxy)."""
import numpy as np, pandas as pd, sys
from common import *
f,c,items,tcut=load(0.8)
n=len(items); rng=np.random.default_rng(0)
tr=f[f.tr]; te=f[~f.tr]
sl_te=slates(te)
def feats(tr, tend):
    imp=np.bincount(tr.i,minlength=n).astype(float); clk=np.bincount(tr.i,weights=tr.clicked,minlength=n)
    g=clk.sum()/imp.sum()
    # day/hour-normalised expected clicks: base rate per hour bucket
    hb=(tr.timestamp//3600).values
    hr=pd.Series(tr.clicked.values).groupby(hb).transform('mean').values
    exp=np.bincount(tr.i,weights=hr,minlength=n)
    # conditional (clicked-slate) appearances, wins, expected wins under equal strength
    cs=tr[tr.groupby('event_id').clicked.transform('sum')>0]
    k=cs.groupby('event_id').i.transform('size').values
    app=np.bincount(cs.i,minlength=n).astype(float); win=np.bincount(cs.i,weights=cs.clicked,minlength=n)
    ewin=np.bincount(cs.i,weights=1.0/k,minlength=n)
    # decayed CTR
    out={'imp':imp,'clk':clk,'g':g,'exp':exp,'app':app,'win':win,'ewin':ewin,'cs':cs,'tr':tr}
    for tau in (12,24,48):
        w=np.exp(-(tend-tr.timestamp.values)/(tau*3600))
        out[f'wimp{tau}']=np.bincount(tr.i,weights=w,minlength=n); out[f'wclk{tau}']=np.bincount(tr.i,weights=w*tr.clicked.values,minlength=n)
    return out
def clogit(cs, l2=1.0, iters=300, lr=0.5):
    """conditional logit on clicked slates: item strengths b, L2 prior."""
    ev=cs.event_id.astype('category').cat.codes.values; it=cs.i.values; y=cs.clicked.values.astype(float)
    b=np.zeros(n); ne=ev.max()+1
    for t in range(iters):
        e=np.exp(b[it]); Z=np.bincount(ev,weights=e,minlength=ne); p=e/Z[ev]
        gr=np.bincount(it,weights=y-p,minlength=n)-l2*b
        h=np.bincount(it,weights=p*(1-p),minlength=n)+l2
        b+=gr/h  # diagonal Newton
    return b
def scorers(F, tend):
    imp,clk,g=F['imp'],F['clk'],F['g']
    S={}
    for pn in (5,20,50,100,200): S[f'ctr_n{pn}']=(clk+pn*g)/(imp+pn)
    S['pop']=clk+1e-6*imp
    for pn in (2,5,10,20): S[f'rr_n{pn}']=(clk+pn)/(F['exp']+pn)          # hour-normalised relative risk
    for pn in (1,3,10): S[f'cwin_n{pn}']=(F['win']+pn)/(F['ewin']+pn)     # win/expected-win in clicked slates
    for l2 in (0.3,1,3): S[f'clogit_l2{l2}']=clogit(F['cs'],l2)
    for tau in (12,24,48): S[f'dctr{tau}_n20']=(F[f'wclk{tau}']+20*g)/(F[f'wimp{tau}']+20)
    return S
F=feats(tr,tcut); S=scorers(F,tcut)
base='ctr_n20'
res={}
for k,s in S.items(): res[k]=eval_scores(s,sl_te,rng)
# noise control: ctr_n20 + noise of the same scale as the gap
print(f"held-out clicked slates {len(sl_te)}, cut {pd.to_datetime(tcut,unit='s')}")
a0,u0,us=res[base]
print(f"{'scorer':16s} slate_acc  d_acc(SE)          AUC     d_auc(SE)")
for k,(a,u,_) in res.items():
    da,sa=boot_diff(a,a0,us); du,su=boot_diff(u,u0,us)
    print(f"{k:16s} {a.mean():.4f}  {da:+.4f}({sa:.4f})  {np.nanmean(u):.4f}  {du:+.4f}({su:.4f})")
# shuffled control: permute the clogit improvement among items
best='clogit_l21'
d=S[best]-S[best].mean(); 
for rep in range(3):
    sh=S[base]+0.0
    perm=rng.permutation(n); s2=np.argsort(np.argsort(S[base]))+0.0  # rank of base
    noise=np.argsort(np.argsort(S[best]))[perm]-np.argsort(np.argsort(S[best]))  # rank diff shuffled
    a,u,_=eval_scores(s2+0.0+0*noise,sl_te,rng)
# proper control: base ranks + shuffled (best-base) rank diffs
rb=np.argsort(np.argsort(S[base])).astype(float); rk=np.argsort(np.argsort(S[best])).astype(float)
for rep in range(3):
    sc=rb+(rk-rb)[rng.permutation(n)]
    a,u,_=eval_scores(sc,sl_te,rng); da,sa=boot_diff(a,a0,us); du,su=boot_diff(u,u0,us)
    print(f"shuffled-control#{rep} d_acc {da:+.4f}({sa:.4f}) d_auc {du:+.4f}({su:.4f})")
# top-K held-out win rate: items ranked by each scorer (catalogue items valid throughout x_pred only matter, but use all)
cs_te=te[te.groupby('event_id').clicked.transform('sum')>0]
k_te=cs_te.groupby('event_id').i.transform('size').values
app=np.bincount(cs_te.i,minlength=n).astype(float); win=np.bincount(cs_te.i,weights=cs_te.clicked,minlength=n)
ewin=np.bincount(cs_te.i,weights=1/k_te,minlength=n)
uq,uinv=np.unique(cs_te.u.values,return_inverse=True)
B=300; W=np.random.default_rng(1).integers(0,len(uq),(B,len(uq)))
def topk_lift(s,K):
    top=np.argsort(-s)[:K]; m=np.isin(cs_te.i.values,top)
    w=cs_te.clicked.values*m; e=(1/k_te)*m
    pt=w.sum()/e.sum()
    ws=np.bincount(uinv,weights=w,minlength=len(uq)); es=np.bincount(uinv,weights=e,minlength=len(uq))
    bs=[ws[x].sum()/es[x].sum() for x in W[:100]]
    return pt,np.std(bs), m.sum()
print("\nheld-out lift (wins / expected wins under equal strength) of each scorer's top-K items")
for K in (10,50,200):
    for k in [base,'ctr_n50','ctr_n100','ctr_n200','pop','rr_n5','cwin_n3','clogit_l21','clogit_l23','dctr24_n20']:
        pt,se,na=topk_lift(S[k],K); print(f"K={K:4d} {k:14s} lift {pt:.3f} ({se:.3f}) n_app {na}")
