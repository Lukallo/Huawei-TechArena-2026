import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score
from scipy.stats import norm
C4=C0+4*86400; Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows].reshape(-1,10)[:,0]
p5=np.load("dl/box2_PROBE_P5_va.npy"); yv=hc[ev]; u=e_user[ev]
Tw=h_ts.min(); print("warm-up start (days before C0):",(C0-Tw)/86400)
# train record before C4
pre=e_ts<C4; n0=np.bincount(e_user[pre],minlength=NU); k0=np.bincount(e_user[pre],hc[pre],minlength=NU)
# per val event: warm-up clicks in ITS history (ts < C0), first visible ts, truncated flag
nw=np.zeros(len(ev)); t1=np.zeros(len(ev)); nh=hl[ev]
for i,e in enumerate(ev):
    ts=h_ts[h_off[e]:h_off[e+1]]; w=ts<C0; nw[i]=w.sum(); t1[i]=ts[0] if len(ts) else C0
trunc=nh==20
span=np.where(trunc,(C0-t1)/86400,(C0-Tw)/86400); span=np.maximum(span,0.25)
dens=nw/span  # warm-up clicks per day
lam=(n0[u]+1)/(4+1)  # events/day before C4, shrunk
rate_w=np.clip(dens/lam,0,1)
print("AUC has-click: train BB rate a=10:",round(roc_auc_score(yv,(k0[u]+6.3)/(n0[u]+10)),4),"| nw:",round(roc_auc_score(yv,nw),4),"| dens:",round(roc_auc_score(yv,dens),4),"| lam:",round(roc_auc_score(yv,lam),4),"| rate_w:",round(roc_auc_score(yv,rate_w),4),"| h_len:",round(roc_auc_score(yv,nh),4))
for m,lab in [(n0[u]<=3,"users with <=3 train events"),((n0[u]>3)&(n0[u]<=10),"4-10"),(n0[u]>10,">10")]:
    print(f"  {lab} ({m.mean():.2f}): BB {roc_auc_score(yv[m],((k0[u]+6.3)/(n0[u]+10))[m]):.4f} rate_w {roc_auc_score(yv[m],rate_w[m]):.4f} dens {roc_auc_score(yv[m],dens[m]):.4f} nw {roc_auc_score(yv[m],nw[m]):.4f}")
# combined BB with warm-up prior: a0 pseudo events at rate_w (shrunk to global 0.63)
f=fold(ev)
def comb(a0,shr): rw=(rate_w*span*lam+shr*0.63)/(span*lam+shr); return (k0[u]+a0*rw+ (10-a0)*0.63)/(n0[u]+10)
for a0 in [0,2,5,8,10]:
    for shr in [1,3]:
        s=comb(a0,shr); print(f"a0 {a0} shr {shr}: has-click AUC {roc_auc_score(yv,s):.4f}")
# ADD gate on P5: offset = z(logit(s)) event-level
def gate(off,label):
    off=np.repeat(off,10); off=(off-off.mean())/off.std(); res=[]
    gs=np.linspace(0,0.2,41)
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.repeat(np.isin(f,sel),10); a=[roc_auc_score(y[ms],p5[ms]+g*off[ms]) for g in gs]; g=gs[int(np.argmax(a))]
        per=[roc_auc_score(y[np.repeat(f==c,10)],p5[np.repeat(f==c,10)]+g*off[np.repeat(f==c,10)])-roc_auc_score(y[np.repeat(f==c,10)],p5[np.repeat(f==c,10)]) for c in conf]
        res.append((g,per))
    print(f"ADD {label}: g {res[0][0]:.3f}/{res[1][0]:.3f} confirm e-5 {np.round(np.array(res[0][1])*1e5,1)} {np.round(np.array(res[1][1])*1e5,1)}")
gate(norm.ppf(np.clip(comb(0,1),0.01,0.99)),"BB train-only (R102-like, should be ~absorbed)")
gate(norm.ppf(np.clip(comb(5,3),0.01,0.99)),"BB + warm-up prior a0=5")
gate(norm.ppf(np.clip(comb(8,3),0.01,0.99)),"BB + warm-up prior a0=8")
gate(norm.ppf(np.clip(rate_w*0.98+0.01,0.01,0.99)),"rate_w alone")
gate(np.log1p(dens),"log warm-up density alone")
