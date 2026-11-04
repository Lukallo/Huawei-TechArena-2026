"""L22-family rider read on the SHIPPED base (RAY + 0.010*z(L22B30)): NAME=x VA=path [D6=path] python l22fam_read.py
legs: g per select pair / confirm other, std / delay-w / activity-w, boot P, measured event-shuffle cost (net >= 2x), d6 fresh at val g on RAY_d6 + 0.010*z(L22B30_d6)."""
import sys, os, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
exec(open("work/crowd_read.py").read().split("c=np.load")[0])   # ray, f, y, wd, wa, ev
NAME=os.environ["NAME"]; L="dl/l22/data/r8/d6/"
lv=np.load(L+"lev2_L22B30_va.npy").astype(float).ravel(); zl=(lv-lv.mean())/lv.std(); BASE=os.environ.get("BASE","rayl22"); base=ray+(0.010*zl if BASE=="rayl22" else 0.0)
col=np.load(os.environ["VA"]).astype(float).ravel(); fin=np.isfinite(col); col=np.where(fin,col,0.0); N=len(y); E=N//10
m,s=col.mean(),col.std(); z=(col-m)/s; lo,hi=np.percentile(z,[0.1,99.9]); z=np.clip(z,lo,hi)
fe=fold(ev.reshape(-1,10)[:,0]); y10=y.reshape(-1,10); b10=base.reshape(-1,10)
print(f"== {NAME}: finite {fin.mean():.4f}, nonzero {np.mean(col!=0):.4f}, alone AUC {AUC(y,col):.5f}, corr with L22B30 {np.corrcoef(z,zl)[0,1]:+.3f}, within-corr with base {np.corrcoef(z-np.repeat(z.reshape(-1,10).mean(1),10),base-np.repeat(b10.mean(1),10))[0,1]:+.3f}, event-mean |mean| {np.abs(z.reshape(-1,10).mean(1)).mean():.3f}; base AUC {AUC(y,base):.6f}")
def boot(fn,mask_ev,B=300,seed=0):
    r=np.random.default_rng(seed); idx=np.where(mask_ev)[0]; return np.mean([fn(r.choice(idx,len(idx)))>0 for _ in range(B)])
gs=np.linspace(-0.05,0.05,51); out10=np.zeros((E,10)); gsel={}
for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
    ms=np.isin(f,sel); a=[AUC(y[ms],base[ms]+g*z[ms]) for g in gs]; g=gs[int(np.argmax(a))]; gsel[sel]=g; mc=np.isin(fe,conf); out10[mc]=(base+g*z).reshape(-1,10)[mc]
res={}
for tag,w in [("std",None),("dw",wd),("aw",wa)]:
    res[tag]=np.array([AUC(y10[fe==h].ravel(),out10[fe==h].ravel(),sample_weight=None if w is None else w.reshape(-1,10)[fe==h].ravel())-AUC(y10[fe==h].ravel(),b10[fe==h].ravel(),sample_weight=None if w is None else w.reshape(-1,10)[fe==h].ravel()) for h in range(4)])*1e6
P=[boot(lambda s_: AUC(y10[s_].ravel(),out10[s_].ravel())-AUC(y10[s_].ravel(),b10[s_].ravel()),fe==h,seed=h) for h in range(4)]
gm=np.mean(list(gsel.values())); rng=np.random.default_rng(22); z10=z.reshape(-1,10); cost=np.mean([(AUC(y,base)-AUC(y,(b10+gm*z10[rng.permutation(E)]).ravel()))*1e6 for _ in range(3)])
print(f"val: g {gsel[(0,1)]:+.3f}/{gsel[(2,3)]:+.3f} | confirm std e-6 {np.round(res['std'],1)} mean {res['std'].mean():+.1f} | dw {np.round(res['dw'],1)} mean {res['dw'].mean():+.1f} | aw {np.round(res['aw'],1)} | boot P {np.round(P,2)} | shuffle cost {cost:+.1f} (bar {2*cost:+.1f}) -> leg5 {'PASS' if res['std'].mean()>=2*cost and res['std'].mean()>0 else 'FAIL'}")
for gfix in [0.005,0.01,0.02]:
    a=base+gfix*z; print(f"   fixed g {gfix}: val pooled {(AUC(y,a)-AUC(y,base))*1e6:+.1f}e-6 halves {np.round([(AUC(y[f==k],a[f==k])-AUC(y[f==k],base[f==k]))*1e6 for k in range(4)],0)}")
if os.environ.get("D6"):
    d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; evs=ev.reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10); f6=np.repeat(fold(ev6),10)
    l6=np.load(L+"lev2_L22B30_d6.npy").astype(float).ravel(); b6=np.load("dl/ray_d6_base.npy")+((0.010*(l6-lv.mean())/lv.std()) if BASE=="rayl22" else 0.0)
    c6=np.load(os.environ["D6"]).astype(float).ravel(); c6=np.where(np.isfinite(c6),c6,0.0); z6=np.clip((c6-m)/s,lo,hi)
    bb=AUC(y6[fresh],b6[fresh])
    for gfix in [gm,0.005,0.01,0.02]:
        a=b6+gfix*z6; print(f"   d6 fresh g {gfix:+.3f}: pooled {(AUC(y6[fresh],a[fresh])-bb)*1e6:+.1f}e-6 halves {np.round([(AUC(y6[fresh&(f6==k)],a[fresh&(f6==k)])-AUC(y6[fresh&(f6==k)],b6[fresh&(f6==k)]))*1e6 for k in range(4)],0)}")
print("== end",NAME)
