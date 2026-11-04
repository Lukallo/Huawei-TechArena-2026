import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); ev=r_ev[rows]; evs=ev.reshape(-1,10)[:,0]; u=e_user[evs]
p5=np.load("dl/box2_PROBE_P5_va.npy"); C4=C0+4*86400
# 1-D calibration (in-sample, diagnostic only)
lr=LogisticRegression(C=1e6).fit(p5[:,None],y); p=lr.predict_proba(p5[:,None])[:,1]; res=y-p
print(f"P5 AUC {AUC(y,p5):.5f}; calibration slope {lr.coef_[0,0]:.3f} intercept {lr.intercept_[0]:.3f}; mean p {p.mean():.4f} mean y {y.mean():.4f}")
y10=y.reshape(-1,10); s10=p5.reshape(-1,10); cl=y10.sum(1)==1
rk=np.zeros(len(y10)); rk[cl]=((rankdata(s10[cl],axis=1)*y10[cl]).sum(1)-1)/9  # within rank of the clicked item (1 = top)
pre=e_ts<C4; n0=np.bincount(e_user[pre],minlength=NU)[u]; hlen=hl[evs]; d=(e_ts[evs]-C4)/3600; tb=e_tb[evs]
icl=np.bincount(r_item[rts<C4],r_click[rts<C4],minlength=NI); pop=icl[r_item[rows]]
ev_idx=np.repeat(np.arange(len(e_ts)),hl); keyh=np.unique(ev_idx.astype(np.int64)*NI+h_item.astype(np.int64)); rep=np.isin(ev.astype(np.int64)*NI+r_item[rows].astype(np.int64),keyh)
nrep=rep.reshape(-1,10).sum(1); slot=np.tile(np.arange(10),len(y10)); smax=s10.max(1); sspread=s10.max(1)-np.median(s10,1)
def strat(name,key,bins,row_level=True):
    print(f"\n== by {name}")
    kk=key if row_level else np.repeat(key,10)
    for a,b in zip(bins[:-1],bins[1:]):
        m=(kk>=a)&(kk<b)
        if m.sum()<2000: continue
        me=m.reshape(-1,10)[:,0] if not row_level else None
        wa=f"{rk[cl&me].mean():.4f}" if (not row_level and (cl&me).sum()>100) else "   -  "
        print(f"  [{a:>8.3g},{b:>8.3g}) rows {m.mean():.3f} | y {y[m].mean():.4f} p {p[m].mean():.4f} resid {res[m].mean()*1e3:+.2f}e-3 | AUC in stratum {AUC(y[m],p5[m]):.4f} | within-rank(clicked) {wa}")
strat("user pre-cut events",n0,[0,1,3,6,11,21,51,10**6],False)
strat("h_len",hlen,[0,1,5,13,20,21],False)
strat("delay h",d,[0,8,15.4,31.5,68.8,200],False)
strat("time bucket",tb,[0,1,2,3,4],False)
strat("repeats in slate",nrep,[0,1,2,10],False)
strat("slate P5 max (probit)",smax,np.quantile(smax,[0,.2,.4,.6,.8,1.0])+np.array([0,0,0,0,0,1e-9]),False)
strat("slate P5 spread max-median",sspread,np.quantile(sspread,[0,.2,.4,.6,.8,1.0])+np.array([0,0,0,0,0,1e-9]),False)
strat("item clicks<C4 (row)",pop,[0,3,8,15,30,60,10**6],True)
strat("slot (row order in event)",slot,np.arange(11),True)
strat("row is repeat",rep.astype(int),[0,1,2],True)
# within-event: clicked item's relative popularity rank and relative P5 rank
pr10=rankdata(pop.reshape(-1,10),axis=1); print("\nclicked item's within-slate popularity rank (1=least popular) distribution:",np.bincount(((pr10*y10).sum(1)[cl]).round().astype(int),minlength=11)[1:]/cl.sum())
print("clicked item's within-slate P5 rank (10=top):",np.bincount(((rankdata(s10,axis=1)*y10).sum(1)[cl]).round().astype(int),minlength=11)[1:]/cl.sum())
# residual vs within-event relative features: does slate-relative popularity carry residual signal?
rel_pop=(pop.reshape(-1,10)-pop.reshape(-1,10).mean(1,keepdims=True)).ravel(); rel_p5=(s10-s10.mean(1,keepdims=True)).ravel()
for nm,f in [("slate-relative log pop",np.log1p(pop)-np.repeat(np.log1p(pop).reshape(-1,10).mean(1),10)),("gap to slate best P5",np.repeat(smax,10)-p5),("n strong (P5>1.5) in slate",np.repeat((s10>1.5).sum(1),10)),("softmax-norm P5 (b=1)",(np.exp(s10)/np.exp(s10).sum(1,keepdims=True)).ravel())]:
    c=np.corrcoef(res,f)[0,1]; print(f"corr(residual, {nm}) = {c:+.4f}")
