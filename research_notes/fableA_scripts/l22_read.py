import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
exec(open("work/crowd_read.py").read().split("c=np.load")[0])   # rebuilds ray (val) and f, y, wd, wa
L="dl/l22/data/"; c1=np.load("dl/box5_c1crowd_ray_va.npy").astype(float).ravel()
cols={"L22B30":np.load(L+"r8/d6/lev2_L22B30_va.npy").astype(float).ravel(),"L22seg20":np.load(L+"fable_L22_seg20_va.npy").astype(float).ravel(),"C1crowd":c1}
Zc={k:(v-v.mean())/v.std() for k,v in cols.items()}
for k,z in Zc.items(): print(f"{k}: alone AUC {AUC(y,cols[k]):.5f}, event-mean |mean| {np.abs(z.reshape(-1,10).mean(1)).mean():.4f}, corr with RAY within {np.corrcoef(z,ray-np.repeat(ray.reshape(-1,10).mean(1),10))[0,1]:+.3f}, corr with C1 {np.corrcoef(z,Zc['C1crowd'])[0,1]:+.3f}")
rng=np.random.default_rng(0); gs=np.linspace(-0.3,0.3,61)
def gate1(z,label):
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f,sel); a=[AUC(y[ms],ray[ms]+g*z[ms]) for g in gs]; g=gs[int(np.argmax(a))]
        res={tag:[(AUC(y[f==k],ray[f==k]+g*z[f==k],sample_weight=None if wt is None else wt[f==k])-AUC(y[f==k],ray[f==k],sample_weight=None if wt is None else wt[f==k]))*1e6 for k in conf] for tag,wt in [("std",None),("dw",wd),("aw",wa)]}
        z10=z.reshape(-1,10); sh=z10[rng.permutation(len(z10))].ravel(); cost=np.mean([(AUC(y[f==k],ray[f==k]+g*sh[f==k])-AUC(y[f==k],ray[f==k]))*1e6 for k in conf])
        print(f"  {label} select {sel}: g {g:+.3f} | confirm std {np.round(res['std'],1)} dw {np.round(res['dw'],1)} aw {np.round(res['aw'],1)} | cost {cost:+.1f}")
for k in ["L22B30","L22seg20"]: gate1(Zc[k],k)
# joint C1 + L22B30: grid over both g on the select pair
print("joint C1 + L22B30 (grid 2-D on select pair):")
g1s=np.linspace(-0.08,0,9); g2s=np.linspace(-0.1,0.1,11)
for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
    ms=np.isin(f,sel); best=max(((AUC(y[ms],ray[ms]+a*Zc["C1crowd"][ms]+b*Zc["L22B30"][ms]),a,b) for a in g1s for b in g2s)); _,ga,gb=best
    arm=ray+ga*Zc["C1crowd"]+gb*Zc["L22B30"]; per=[(AUC(y[f==k],arm[f==k])-AUC(y[f==k],ray[f==k]))*1e6 for k in conf]
    sh=(lambda z: z.reshape(-1,10)[rng.permutation(len(z)//10)].ravel()); cost=np.mean([(AUC(y[f==k],(ray+ga*sh(Zc["C1crowd"])+gb*sh(Zc["L22B30"]))[f==k])-AUC(y[f==k],ray[f==k]))*1e6 for k in conf])
    print(f"  select {sel}: gC1 {ga:+.3f} gL22 {gb:+.3f} | confirm std {np.round(per,1)} | cost {cost:+.1f}")
# d6 for L22 (RAY d6 base)
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; evs=ev.reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10); f6=np.repeat(fold(ev6),10)
rayd=np.load("dl/ray_d6_base.npy"); base6=AUC(y6[fresh],rayd[fresh])
for k,fn in [("L22B30","r8/d6/lev2_L22B30_d6.npy"),("L22seg20","r8/d6/lev2_L22_seg20_d6.npy")]:
    d6=np.load(L+fn).astype(float).ravel(); v=cols[k]; z6=(d6-v.mean())/v.std()
    for gfix in [0.03,0.05,-0.03]:
        print(f"  d6 {k} g fixed {gfix:+.2f}: fresh Δ {(AUC(y6[fresh],(rayd+gfix*z6)[fresh])-base6)*1e6:+.1f}e-6", end=" |")
    gs6=np.linspace(-0.2,0.2,41); out=[]
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f6,sel)&fresh; mc=np.isin(f6,conf)&fresh; a=[AUC(y6[ms],(rayd+g*z6)[ms]) for g in gs6]; g=gs6[int(np.argmax(a))]; out.append((g,(AUC(y6[mc],(rayd+g*z6)[mc])-AUC(y6[mc],rayd[mc]))*1e6))
    print(f" d6 refit: g {out[0][0]:+.3f}/{out[1][0]:+.3f} confirm {out[0][1]:+.1f}/{out[1][1]:+.1f}e-6")
