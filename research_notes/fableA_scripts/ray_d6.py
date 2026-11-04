import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
Z=np.load("dl/box_pool.npz"); evs=r_ev[Z["va_rowidx"]].reshape(-1,10)[:,0]
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10); N6=len(y6)
X6=np.load("dl/box3_r171_X_d6.npy").astype(float); wv=np.array(json.load(open("dl/r170_final_weights.json"))["w_p5_control_all_c4"]); avail=~np.isnan(X6).any(0)
p5d=norm.ppf(rankdata((X6[:,avail]*wv[avail]).sum(1)/wv[avail].sum())/(N6+1))+0.07*np.load("dl/box1_f24n_sig0_d6.npy")+0.02*np.load("dl/magpie_d6_r102.npy")+np.load("dl/box5_r95off_d6.npy")+0.034*np.load("dl/wolf_w6b_d6.npy")
comps={"gA5":("box1c_gA5comp_dm",0.0375,"box1c_gA5comp_dm_d6.npy"),"t_b14_max":("box2_gE_tb14max",0.0175,"box2_tb14max_d6.npy"),"limpctr":("box1c_gA_i_limp_x_i_ctr_W",0.01625,"box1c_gA_i_limp_x_i_ctr_W_d6.npy"),"anti10":("box1c_anti10_add",0.01875,"box1c_anti10_add_d6.npy"),"cdm":("jules_cdm",-0.0125,"jules_cdm_meansim_d6.npy"),"L1":("box4_L1",0.4,"box4_L1_d6.npy")}
off6=np.zeros(N6)
for k,(stem,g,d6f) in comps.items():
    va=np.load(f"dl/{stem}_va.npy").astype(float).ravel(); d6=np.load(f"dl/{d6f}").astype(float).ravel()
    if k=="L1": z=d6
    else: m,s=va.mean(),va.std(); zv=(va-m)/s; lo,hi=np.percentile(zv,[0.1,99.9]); z=np.clip((d6-m)/s,lo,hi)
    off6+=g*z
p9d=p5d+off6; pr=lambda c: norm.ppf(rankdata(c)/(N6+1)); rayd=0.6*pr(p5d)+0.4*pr(p9d)
print(f"d6 fresh AUC: P5-like {AUC(y6[fresh],p5d[fresh]):.6f} (box3 0.844194) | P9-like {AUC(y6[fresh],p9d[fresh]):.6f} | RAY-like {AUC(y6[fresh],rayd[fresh]):.6f} (box1 hess_d6: 0.844220)")
np.save("dl/ray_d6_base.npy",rayd); np.save("dl/p5like_d6_base.npy",p5d); print("saved dl/ray_d6_base.npy")
