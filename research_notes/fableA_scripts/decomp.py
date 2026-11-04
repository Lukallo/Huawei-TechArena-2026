import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
import pandas as pd
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); evv=r_ev[rows]; evs=evv.reshape(-1,10)[:,0]
p5=np.load("dl/box2_PROBE_P5_va.npy"); base=AUC(y,p5)
E=dict(np.load("dl/data/data/eval.npz")); p5c=pd.read_csv("dl/box2_PROBE_P5.csv"); pos=pd.Series(np.arange(len(E["r_rowid"])),index=E["r_rowid"]).reindex(p5c.rowid.values).values.astype(int); rev=E["r_ev"]  # ev files are in eval.npz order
# d6
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10)
X6=np.load("dl/box3_r171_X_d6.npy").astype(float); wv=np.array(json.load(open("dl/r170_final_weights.json"))["w_p5_control_all_c4"]); avail=~np.isnan(X6).any(0)
b6=norm.ppf(rankdata((X6[:,avail]*wv[avail]).sum(1)/wv[avail].sum())/(len(y6)+1))+0.07*np.load("dl/box1_f24n_sig0_d6.npy")+0.02*np.load("dl/magpie_d6_r102.npy")+np.load("dl/box5_r95off_d6.npy")+0.034*np.load("dl/wolf_w6b_d6.npy")
base6=AUC(y6[fresh],b6[fresh])
comps={"gA5":("box1c_gA5comp_dm",0.0375,"box1c_gA5comp_dm_d6.npy"),"t_b14_max":("box2_gE_tb14max",0.0175,"box2_tb14max_d6.npy"),"i_limp_x_i_ctr":("box1c_gA_i_limp_x_i_ctr_W",0.01625,"box1c_gA_i_limp_x_i_ctr_W_d6.npy"),"anti10":("box1c_anti10_add",0.01875,"box1c_anti10_add_d6.npy"),"cdm":("jules_cdm",-0.0125,"jules_cdm_meansim_d6.npy"),"L1":("box4_L1",0.4,"box4_L1_d6.npy"),"s2pt (P6)":("box4_s2pt",0.024,None),"J6 (P10)":("box1_j6n16",0.025,"box1_j6n16_d6.npy")}
rng=np.random.default_rng(0)
def shuf_ev(z,n=10):  # permute whole events (keeps the marginal, destroys between+within information)
    z10=z.reshape(-1,n); return z10[rng.permutation(len(z10))].ravel()
def shuf_w(z):
    z10=z.reshape(-1,10).copy(); idx=np.argsort(rng.random(z10.shape),axis=1); return np.take_along_axis(z10,idx,1).ravel()
print(f"{'component':16s} {'g':>8s} | val net | cost(ev-shuf) cost(w-shuf) | gross | eval sd between/within (probit) | d6 net | d6 cost | d6 gross | f_d6")
tot_v=np.zeros(N); tot_e=np.zeros(len(rev)); tot6=np.zeros(len(y6))
for k,(stem,g,d6f) in comps.items():
    va=np.load(f"dl/{stem}_va.npy").astype(float).ravel(); ev=np.load(f"dl/{stem}_ev.npy").astype(float).ravel()
    raw=k in ("L1","J6 (P10)")
    if raw: zv,ze=va,ev; m,s=0,1
    else:
        m,s=va.mean(),va.std(); zv,ze=(va-m)/s,(ev-m)/s; lo,hi=np.percentile(zv,[0.1,99.9]); zv,ze=np.clip(zv,lo,hi),np.clip(ze,lo,hi)
    net=(AUC(y,p5+g*zv)-base)*1e6
    ce=np.mean([(AUC(y,p5+g*shuf_ev(zv))-base)*1e6 for _ in range(3)]); cw=np.mean([(AUC(y,p5+g*shuf_w(zv))-base)*1e6 for _ in range(3)])
    pe=g*ze; em=(np.bincount(rev,pe)/np.bincount(rev)); sb,sw=em.std(),(pe-em[rev]).std()
    if k not in ("s2pt (P6)","J6 (P10)"): tot_v+=g*zv; tot_e+=pe
    line=f"{k:16s} {g:+8.4f} | {net:+7.1f} | {ce:+7.1f} {cw:+7.1f} | {net-ce:+6.1f} | {sb:.4f} / {sw:.4f}"
    if d6f:
        d6=np.load(f"dl/{d6f}").astype(float).ravel(); z6=d6 if raw else np.clip((d6-m)/s,lo,hi)
        n6=(AUC(y6[fresh],(b6+g*z6)[fresh])-base6)*1e6; c6=np.mean([(AUC(y6[fresh],(b6+g*shuf_ev(z6))[fresh])-base6)*1e6 for _ in range(3)])
        line+=f" | {n6:+7.1f} | {c6:+7.1f} | {n6-c6:+6.1f} | {(n6-c6)/max(net-ce,1e-9):5.2f}"
        if k not in ("s2pt (P6)","J6 (P10)"): tot6+=g*z6
    print(line,flush=True)
# bundle (P9 pieces jointly, = P7 pieces + L1)
net=(AUC(y,p5+tot_v)-base)*1e6; ce=np.mean([(AUC(y,p5+shuf_ev(tot_v))-base)*1e6 for _ in range(3)]); em=np.bincount(rev,tot_e)/np.bincount(rev)
n6=(AUC(y6[fresh],(b6+tot6)[fresh])-base6)*1e6; c6=np.mean([(AUC(y6[fresh],(b6+shuf_ev(tot6))[fresh])-base6)*1e6 for _ in range(3)])
print(f"{'P9 BUNDLE':16s} {'':8s} | {net:+7.1f} | {ce:+7.1f} {'':7s} | {net-ce:+6.1f} | {em.std():.4f} / {(tot_e-em[rev]).std():.4f} | {n6:+7.1f} | {c6:+7.1f} | {n6-c6:+6.1f} | {(n6-c6)/(net-ce):5.2f}   (public: net −39, fitted eval info +180, eval cost −219)")
