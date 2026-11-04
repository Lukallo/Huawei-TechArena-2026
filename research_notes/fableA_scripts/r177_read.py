import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); E=N//10; ev=r_ev[rows]; evs=ev.reshape(-1,10)[:,0]
X=np.load("dl/box3_r170_X_c4.npy").astype(float); XP=np.column_stack([rankdata(X[:,k])/N for k in range(29)]); NB=np.load("dl/box3_P5_nonblend_va.npy").astype(float).ravel()
p5=np.load("dl/box2_PROBE_P5_va.npy"); B=json.load(open("dl/bob_r177_weights_h0.json")); W=B["W"]
pr=lambda c: norm.ppf(rankdata(c)/(N+1)); post=lambda w: pr(XP@(np.array(w)/np.sum(w)))+NB
print("ctl_4 == P5 shipped?  AUC ctl_4 post",round(AUC(y,post(W["ctl_4"])),6),"P5",round(AUC(y,p5),6))
# bob's halves: gate.py style rng(HSEED=0), 2 reps x 2 halves over pool events in pool order
rng=np.random.default_rng(0); halves=[]
for rep in range(2):
    h=np.repeat(rng.random(E)<0.5,10); halves+=[h,~h]
wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy"); y10=y.reshape(-1,10)
def boot(a,c,mask,Bn=400,seed=0):
    r=np.random.default_rng(seed); idx=np.where(mask.reshape(-1,10)[:,0])[0]; a10=a.reshape(-1,10); c10=c.reshape(-1,10); out=[]
    for _ in range(Bn):
        s=r.choice(idx,len(idx)); out.append(AUC(y10[s].ravel(),a10[s].ravel())-AUC(y10[s].ravel(),c10[s].ravel()))
    return (np.array(out)>0).mean()
for arm in ["c_bag64x24","a_shrink","b_sqrt"]:
    res={"std":[],"delayw":[],"actw":[]}; P=[]
    for h in range(4):
        te=~halves[h]; a=post(W[f"{arm}_{h}"]); c=post(W[f"ctl_{h}"])
        for tag,w in [("std",None),("delayw",wd),("actw",wa)]:
            ww=None if w is None else w[te]; res[tag].append((AUC(y[te],a[te],sample_weight=ww)-AUC(y[te],c[te],sample_weight=ww))*1e6)
        P.append(boot(a,c,te,seed=h))
    print(f"{arm}: arm − control on TEST halves h0..h3 (e-6): std {np.round(res['std'],1)} mean {np.mean(res['std']):+.1f} | delayw {np.round(res['delayw'],1)} | actw {np.round(res['actw'],1)} | boot P {np.round(P,2)}")
# d6: P5-like base with all-C4 counts (arm _4 vs ctl_4) over the 18 available members, fresh events; shipped offsets and jointly refit scales
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10); f6=np.repeat(fold(ev6),10)
X6=np.load("dl/box3_r171_X_d6.npy").astype(float); avail=~np.isnan(X6).any(0)
f24=np.load("dl/box1_f24n_sig0_d6.npy").astype(float); r102=np.load("dl/magpie_d6_r102.npy").astype(float); r95=np.load("dl/box5_r95off_d6.npy").astype(float); w6=np.load("dl/wolf_w6b_d6.npy").astype(float)
def base6(w): w=np.array(w); return norm.ppf(rankdata((X6[:,avail]*w[avail]).sum(1)/w[avail].sum())/(len(y6)+1))
def sc(b,s): return b+s[0]*0.07*f24+s[1]*0.02*r102+s[2]*r95+s[3]*0.034*w6
grid=[0,0.5,0.75,1.0,1.25,1.5,2.0]
def refit(b,ms):
    s=[1.0]*4
    for it in range(2):
        for j in range(4): s[j]=max(grid,key=lambda g: AUC(y6[ms],sc(b,s[:j]+[g]+s[j+1:])[ms]))
    return s
for arm in ["c_bag64x24","a_shrink","b_sqrt"]:
    ba=base6(W[f"{arm}_4"]); bc=base6(W["ctl_4"])
    fixed=(AUC(y6[fresh],sc(ba,[1]*4)[fresh])-AUC(y6[fresh],sc(bc,[1]*4)[fresh]))*1e6
    per=[]; 
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f6,sel)&fresh; mc=np.isin(f6,conf)&fresh; sa=refit(ba,ms); scc=refit(bc,ms)
        per.append(((AUC(y6[mc],sc(ba,sa)[mc])-AUC(y6[mc],sc(bc,scc)[mc]))*1e6, sa, scc))
    print(f"{arm} d6 fresh, all-C4 counts vs P5's: shipped offsets Δ {fixed:+.1f}e-6 | jointly refit scales per half: Δ {per[0][0]:+.1f} (arm {per[0][1]} ctl {per[0][2]}), {per[1][0]:+.1f} (arm {per[1][1]} ctl {per[1][2]})")
