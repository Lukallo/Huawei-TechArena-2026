import numpy as np, sys, json, time
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score as AUC
D=sys.argv[1]
Z=np.load(f"{D}/p5in_adx__pool_rg__pool_r6_rg.npz"); print(list(Z.keys())[:20])
y=Z["y_va"].astype(int); N=len(y); print("N",N,"pos",y.mean(), "events",N//10)
ld=lambda n: np.load(f"{D}/{n}").astype(np.float64).ravel()
files=dict(P5="box2_PROBE_P5_va.npy",P5off="box3_P5_off_va.npy",P5off2="p5in_probe_p5__off_va.npy",P6="box2_PROBE_P6_va.npy",P9="box2_PROBE_P9_va.npy",P10="box2_PROBE_P10_va.npy",
 P9off="rayin_autob__P9_L1_staged__off_va.npy",gA5="box1c_gA5comp_dm_va.npy",tb14="rayin_gA__box2_gE_tb14max_va.npy",limp="box1c_gA_i_limp_x_i_ctr_W_va.npy",anti10="box1c_anti10_add_va.npy",cdm="jules_cdm_va.npy",L1="box4_L1_va.npy",
 s2pt="box4_s2pt_va.npy",J6="box1_j6n16_va.npy",jb015="magpie_f24jb015bu03_va.npy",f24="fm_f24_va.npy",w6b="wolf_w6b_va.npy",r102="box3_r102_va.npy",r95off="p5in_probe_p4__r95off_va.npy")
X={k:ld(v) for k,v in files.items()}
pr=lambda x: norm.ppf((rankdata(x)-0.5)/len(x))
for k,v in X.items():
    print(f"{k:7s} len {len(v)} mean {v.mean():+.4f} sd {v.std():.4f} min {v.min():+.3f} max {v.max():+.3f} AUC {AUC(y,v):.6f}")
z5=pr(X["P5"]); z9=pr(X["P9"])
ray=0.6*z5+0.4*z9
print("AUC P5 %.6f P9 %.6f RAY %.6f  RAY-P5 %+.6f  P9-P5 %+.6f"%(AUC(y,z5),AUC(y,z9),AUC(y,ray),AUC(y,ray)-AUC(y,z5),AUC(y,z9)-AUC(y,z5)))
d9=z9-z5; print("P9-P5 in probit-rank: sd %.5f"%d9.std())
# how do pieces relate
g=dict(gA5=0.0375,tb14=0.0175,limp=0.01625,anti10=0.01875,cdm=-0.0125,L1=0.4)
rec=sum(g[k]*X[k] for k in g)
print("corr(d9, sum g*piece) %.4f ; sd rec %.5f"%(np.corrcoef(d9,rec)[0,1],rec.std()))
for k in g: print(k,"corr with d9 %.3f"%np.corrcoef(d9,X[k])[0,1], "corr with P5off-P5 %.3f"%np.corrcoef(X["P5off"]-X["P5"],X[k])[0,1])
print("P5off vs P5 corr %.6f, P5off2 vs P5off max|diff| %.3g"%(np.corrcoef(X["P5off"],X["P5"])[0,1],np.abs(X["P5off2"]-X["P5off"]).max()))
print("P9off vs P9 corr %.6f"%np.corrcoef(X["P9off"],X["P9"])[0,1], "P9off-P5off vs d9 corr %.4f"%np.corrcoef(X["P9off"]-X["P5off"],d9)[0,1])
print("P6-P5 (probit) vs s2pt corr %.4f"%np.corrcoef(pr(X["P6"])-z5,X["s2pt"])[0,1])
print("P10-P5 (probit) vs J6 corr %.4f"%np.corrcoef(pr(X["P10"])-z5,X["J6"])[0,1])
