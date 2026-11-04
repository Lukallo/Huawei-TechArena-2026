"""Joint lag-gated swap of J40d + J26 (and + i2c) in P5's exact form with a per-half Caruana-48 refit (select pair fits, confirm pair reads), vs the same refit on the
shipped columns (paired control). Then transplant the confirm-half scores onto B+L22: new = BL + (pr(arm) - pr(ctl)) per confirm half."""
import sys, os, json, multiprocessing as mp; sys.path.insert(0,"work")
exec(open("work/gated_bl22.py").read().split("arms=[")[0])
def caruana(Xm,yy,steps=48):
    cnt=np.zeros(Xm.shape[1]); cur=np.zeros(len(yy))
    for t in range(steps):
        j=max(range(Xm.shape[1]),key=lambda j: AUC(yy,(cur*t+Xm[:,j])/(t+1))); cnt[j]+=1; cur=(cur*t+Xm[:,j])/(t+1)
    return cnt
V={"CTL":XP}
for nm,arm in [("J40d+J26",["box5_r18j40dk16s4","box6_j26k24r18gs4"]),("all3",list(NL))]:
    XG=XP.copy()
    for m in arm: k,c=gated_col(m); XG[:,k]=rn(c)
    V[nm]=XG
def job(a): nm,h=a; tr=np.isin(f,[(0,1),(2,3)][h]); return a,caruana(V[nm][tr],y[tr])
with mp.get_context("fork").Pool(4) as Pp: W=dict(Pp.map(job,[(nm,h) for nm in V for h in (0,1)],chunksize=1))
S={}
for nm in V:
    sc=np.zeros(N)
    for h,conf in [(0,(2,3)),(1,(0,1))]:
        mc=np.isin(f,conf); w=W[(nm,h)]; sc[mc]=(pr(V[nm]@(w/w.sum()))+NB)[mc]
    S[nm]=sc
ks=[names.index(m) for m in NL]
for nm in ["J40d+J26","all3"]:
    print(f"{nm}: counts of [J40d,J26,i2c] ctl {[ [W[('CTL',h)][k] for k in ks] for h in (0,1)]} arm {[ [W[(nm,h)][k] for k in ks] for h in (0,1)]}")
    a,b=S[nm],S["CTL"]
    print(f"   P5-level arm-ctl: halves {np.round(per(a,b),1)} mean {per(a,b).mean():+.1f} | dw {np.round(per(a,b,wd),1)} | aw {np.round(per(a,b,wa),1)} | lag>=48 slice {np.round(per(a,b,None,gate),0)} | lag<48 {np.round(per(a,b,None,~gate),0)} | boot P {boot(a,b)}")
    new=BL+(pr(a)-pr(b))
    print(f"   transplanted on B+L22: Δ {(AUC(y,new)-AUC(y,BL))*1e6:+.1f} halves {np.round(per(new,BL),1)} boot P {boot(new,BL)}",flush=True)
print("CTL refit vs shipped P5 (how far the per-half refit is from the shipped counts):", np.round(per(S['CTL'],np.load('dl/box2_PROBE_P5_va.npy').astype(float)),1))
