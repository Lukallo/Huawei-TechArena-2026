import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); ev=r_ev[rows]; evs=ev.reshape(-1,10)[:,0]; f=fold(ev)
p5=np.load("dl/box2_PROBE_P5_va.npy"); wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy")
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10)
X6=np.load("dl/box3_r171_X_d6.npy").astype(float); wv=np.array(json.load(open("dl/r170_final_weights.json"))["w_p5_control_all_c4"]); avail=~np.isnan(X6).any(0)
b6=norm.ppf(rankdata((X6[:,avail]*wv[avail]).sum(1)/wv[avail].sum())/(len(y6)+1))+0.07*np.load("dl/box1_f24n_sig0_d6.npy")+0.02*np.load("dl/magpie_d6_r102.npy")+np.load("dl/box5_r95off_d6.npy")+0.034*np.load("dl/wolf_w6b_d6.npy")
comps={"L1":("box4_L1",0.4,"box4_L1_d6.npy",True),"cdm":("jules_cdm",-0.0125,"jules_cdm_meansim_d6.npy",False),"anti10":("box1c_anti10_add",0.01875*0.8,"box1c_anti10_add_d6.npy",False),"limpctr":("box1c_gA_i_limp_x_i_ctr_W",0.01625*0.45,"box1c_gA_i_limp_x_i_ctr_W_d6.npy",False)}
Zv={};Z6={}
for k,(stem,g,d6f,raw) in comps.items():
    va=np.load(f"dl/{stem}_va.npy").astype(float).ravel(); d6=np.load(f"dl/{d6f}").astype(float).ravel()
    if raw: Zv[k],Z6[k]=va,d6
    else:
        m,s=va.mean(),va.std(); zv=(va-m)/s; lo,hi=np.percentile(zv,[0.1,99.9]); Zv[k]=np.clip(zv,lo,hi); Z6[k]=np.clip((d6-m)/s,lo,hi)
base=AUC(y,p5); base6=AUC(y6[fresh],b6[fresh])
def legs(off,off6,label):
    s=p5+off; d=(AUC(y,s)-base)*1e6; dw=(AUC(y,s,sample_weight=wd)-AUC(y,p5,sample_weight=wd))*1e6; aw=(AUC(y,s,sample_weight=wa)-AUC(y,p5,sample_weight=wa))*1e6
    per=[(AUC(y[f==c],s[f==c])-AUC(y[f==c],p5[f==c]))*1e6 for c in range(4)]
    d6=(AUC(y6[fresh],(b6+off6)[fresh])-base6)*1e6
    print(f"{label:34s} val std {d:+6.1f} (halves {np.round(per,0)}) | delay-w {dw:+6.1f} | act-w {aw:+6.1f} | d6 fresh (P5-like base, shipped offsets) {d6:+6.1f} e-6")
for mL1 in (1.0,1.2):
    for mcdm in (1.0,1.5):
        g={"L1":0.4*mL1,"cdm":-0.0125*mcdm,"anti10":0.015,"limpctr":0.0073125}
        off=sum(g[k]*Zv[k] for k in g); off6=sum(g[k]*Z6[k] for k in g); legs(off,off6,f"P11c L1x{mL1} cdm x{mcdm}")
g={"L1":0.44,"cdm":-0.0125*1.25,"anti10":0.015,"limpctr":0.0073125}; legs(sum(g[k]*Zv[k] for k in g),sum(g[k]*Z6[k] for k in g),"P11c centre L1x1.1 cdm x1.25")
# P9 full set for reference
