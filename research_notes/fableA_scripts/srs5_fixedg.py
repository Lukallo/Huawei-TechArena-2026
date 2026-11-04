"""SRS5 vs L22B30 as fixed-g riders on RAY: val std/dw/aw, measured shuffle cost, d6 fresh (RAY d6 base); and the stack order (SRS5 on RAY+L22@.01, L22 on RAY+SRS5@g)."""
import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
exec(open("work/crowd_read.py").read().split("c=np.load")[0])
L="dl/l22/data/r8/d6/"; S="dl/srs5/data/r8/d6/lev3/"
def zpair(va_p,d6_p):
    v=np.load(va_p).astype(float).ravel(); d=np.load(d6_p).astype(float).ravel(); m,s=v.mean(),v.std(); z=(v-m)/s; lo,hi=np.percentile(z,[0.1,99.9]); return np.clip(z,lo,hi), np.clip((d-m)/s,lo,hi)
zl,zl6=zpair(L+"lev2_L22B30_va.npy",L+"lev2_L22B30_d6.npy"); zs,zs6=zpair(S+"lev3_SRS5_va.npy",S+"lev3_SRS5_d6.npy")
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; evs=ev.reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10); f6=np.repeat(fold(ev6),10)
rayd=np.load("dl/ray_d6_base.npy")
rng=np.random.default_rng(0); P=rng.permutation(len(y)//10); P6=rng.permutation(len(y6)//10); sh=lambda x: x.reshape(-1,10)[P].ravel(); sh6=lambda x: x.reshape(-1,10)[P6].ravel()
def row(label,base,b6,z,z6,g):
    b=AUC(y,base); a=base+g*z; per=[(AUC(y[f==k],a[f==k])-AUC(y[f==k],base[f==k]))*1e6 for k in range(4)]
    bb=AUC(y6[fresh],b6[fresh]); a6=b6+g*z6; per6=[(AUC(y6[fresh&(f6==k)],a6[fresh&(f6==k)])-AUC(y6[fresh&(f6==k)],b6[fresh&(f6==k)]))*1e6 for k in range(4)]
    cost=(AUC(y,base+g*sh(z))-b)*1e6; net=(AUC(y,a)-b)*1e6
    print(f"{label:28s} g {g:.3f} | val {net:+6.1f} {np.round(per,0)} | dw {(AUC(y,a,sample_weight=wd)-AUC(y,base,sample_weight=wd))*1e6:+6.1f} | aw {(AUC(y,a,sample_weight=wa)-AUC(y,base,sample_weight=wa))*1e6:+6.1f} | cost {cost:+6.1f} leg5 {'PASS' if net>=-2*cost else 'FAIL'} | d6 {(AUC(y6[fresh],a6[fresh])-bb)*1e6:+6.1f} {np.round(per6,0)} | d6 cost {(AUC(y6[fresh],(b6+g*sh6(z6))[fresh])-bb)*1e6:+6.1f}",flush=True)
for g in [0.005,0.01,0.015,0.02]: row("SRS5 on RAY",ray,rayd,zs,zs6,g)
for g in [0.005,0.01,0.015,0.02]: row("SRS5 on RAY+L22@.010",ray+0.01*zl,rayd+0.01*zl6,zs,zs6,g)
for gs_ in [0.01,0.015]:
    for g in [0.005,0.01]: row(f"L22 on RAY+SRS5@{gs_}",ray+gs_*zs,rayd+gs_*zs6,zl,zl6,g)
# replacement: RAY+SRS5@g vs RAY+L22@.01 directly
for g in [0.01,0.015,0.02]:
    a=ray+g*zs; b=ray+0.01*zl; a6=rayd+g*zs6; b6=rayd+0.01*zl6
    print(f"REPLACE L22@.01 by SRS5@{g}: val {(AUC(y,a)-AUC(y,b))*1e6:+.1f} halves {np.round([(AUC(y[f==k],a[f==k])-AUC(y[f==k],b[f==k]))*1e6 for k in range(4)],0)} | d6 {(AUC(y6[fresh],a6[fresh])-AUC(y6[fresh],b6[fresh]))*1e6:+.1f} halves {np.round([(AUC(y6[fresh&(f6==k)],a6[fresh&(f6==k)])-AUC(y6[fresh&(f6==k)],b6[fresh&(f6==k)]))*1e6 for k in range(4)],0)}")
