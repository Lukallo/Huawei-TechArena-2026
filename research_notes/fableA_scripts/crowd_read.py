import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); ev=r_ev[rows]; f=fold(ev)
p5=np.load("dl/box2_PROBE_P5_va.npy"); wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy")
comps={"gA5":("box1c_gA5comp_dm",0.0375),"t_b14_max":("box2_gE_tb14max",0.0175),"limpctr":("box1c_gA_i_limp_x_i_ctr_W",0.01625),"anti10":("box1c_anti10_add",0.01875),"cdm":("jules_cdm",-0.0125),"L1":("box4_L1",0.4)}
off=np.zeros(N)
for k,(stem,g) in comps.items():
    va=np.load(f"dl/{stem}_va.npy").astype(float).ravel()
    if k=="L1": z=va
    else: z=(va-va.mean())/va.std(); lo,hi=np.percentile(z,[0.1,99.9]); z=np.clip(z,lo,hi)
    off+=g*z
p9=p5+off; pr=lambda c: norm.ppf(rankdata(c)/(N+1)); ray=0.6*pr(p5)+0.4*pr(p9)
print(f"P9 rebuilt: AUC {AUC(y,p9):.6f} (P5 {AUC(y,p5):.6f}, +{(AUC(y,p9)-AUC(y,p5))*1e6:.1f}e-6; box3 posted +304); RAY val {AUC(y,ray):.6f} (box3 0.819530)")
c=np.load("dl/box5_c1crowd_ray_va.npy").astype(float).ravel(); z=(c-c.mean())/c.std(); base=AUC(y,ray)
rng=np.random.default_rng(0); gs=np.linspace(-0.3,0.3,61)
for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
    ms=np.isin(f,sel); a=[AUC(y[ms],ray[ms]+g*z[ms]) for g in gs]; g=gs[int(np.argmax(a))]
    res={}
    for tag,wt in [("std",None),("dw",wd),("aw",wa)]:
        res[tag]=[(AUC(y[f==k],ray[f==k]+g*z[f==k],sample_weight=None if wt is None else wt[f==k])-AUC(y[f==k],ray[f==k],sample_weight=None if wt is None else wt[f==k]))*1e6 for k in conf]
    z10=z.reshape(-1,10); sh=z10[rng.permutation(len(z10))].ravel(); cost=np.mean([(AUC(y[f==k],ray[f==k]+g*sh[f==k])-AUC(y[f==k],ray[f==k]))*1e6 for k in conf])
    print(f"select {sel}: g {g:+.3f} (select gain {(max(a)-a[30])*1e6:+.1f}) | confirm std {np.round(res['std'],1)} delay-w {np.round(res['dw'],1)} act-w {np.round(res['aw'],1)} | event-shuffle cost at g {cost:+.1f} e-6")
print("alone AUC of the column:",round(AUC(y,c),5),"corr with RAY within:",round(np.corrcoef(z, ray-np.repeat(ray.reshape(-1,10).mean(1),10))[0,1],4))
