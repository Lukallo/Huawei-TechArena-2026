"""bob's (5)B: jules_cdm restricted to cold events (h_len <= 2) as an offset ADD on P5; A (full cdm) alongside for reference. 5 legs + d6 (P5-like base)."""
import sys, json, hashlib; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
md5=lambda p: hashlib.md5(open(p,"rb").read()).hexdigest()[:8]
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows]; evs=ev.reshape(-1,10)[:,0]; N=len(y); E=N//10; f=fold(ev); fe=fold(evs)
p5=np.load("dl/box2_PROBE_P5_va.npy").astype(float); wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy")
va=np.load("dl/jules_cdm_va.npy").astype(float).ravel(); d6c=np.load("dl/jules_cdm_meansim_d6.npy").astype(float).ravel(); print("cdm va",md5("dl/jules_cdm_va.npy"),"d6",md5("dl/jules_cdm_meansim_d6.npy"))
m,s=va.mean(),va.std(); zv=(va-m)/s; lo,hi=np.percentile(zv,[0.1,99.9]); zv=np.clip(zv,lo,hi); z6=np.clip((d6c-m)/s,lo,hi)
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fresh=~np.isin(ev6,evs); f6=fold(ev6)
X6=np.load("dl/box3_r171_X_d6.npy").astype(float); wv=np.array(json.load(open("dl/r170_final_weights.json"))["w_p5_control_all_c4"]); avail=~np.isnan(X6).any(0)
pr=lambda x: norm.ppf(rankdata(x)/(len(x)+1))
pb=pr((X6[:,avail]*wv[avail]).sum(1)/wv[avail].sum())+0.07*np.load("dl/box1_f24n_sig0_d6.npy")+0.02*np.load("dl/magpie_d6_r102.npy").ravel()+np.load("dl/box5_r95off_d6.npy").ravel()+0.034*np.load("dl/wolf_w6b_d6.npy")
cold=(hl[ev]<=2); cold6=(hl[r_ev[d6rows]]<=2); print(f"cold rows (h_len<=2) val {cold.mean():.3f}, d6 {cold6.mean():.3f} (fresh {cold6.reshape(-1,10)[:,0][fresh].mean():.3f})")
y10=y.reshape(-1,10); p510=p5.reshape(-1,10); rng=np.random.default_rng(5)
def boot(fn,mask_ev,B=300,seed=0):
    r=np.random.default_rng(seed); idx=np.where(mask_ev)[0]; return np.mean([fn(r.choice(idx,len(idx)))>0 for _ in range(B)])
def read(D,D6,label,gs):
    out10=np.zeros((E,10)); gsel={}
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f,sel); a=[AUC(y[ms],p5[ms]+g*D[ms]) for g in gs]; g=gs[int(np.argmax(a))]; gsel[sel]=g; mc=np.isin(fe,conf); out10[mc]=(p5+g*D).reshape(-1,10)[mc]
    res={}
    for tag,w in [("std",None),("dw",wd),("aw",wa)]:
        res[tag]=np.array([AUC(y10[fe==h].ravel(),out10[fe==h].ravel(),sample_weight=None if w is None else w.reshape(-1,10)[fe==h].ravel())-AUC(y10[fe==h].ravel(),p510[fe==h].ravel(),sample_weight=None if w is None else w.reshape(-1,10)[fe==h].ravel()) for h in range(4)])*1e6
    P=[boot(lambda s_: AUC(y10[s_].ravel(),out10[s_].ravel())-AUC(y10[s_].ravel(),p510[s_].ravel()),fe==h,seed=h) for h in range(4)]
    gm=np.mean(list(gsel.values())); D10=D.reshape(-1,10); cost=np.mean([(AUC(y,p5)-AUC(y,(p510+gm*D10[rng.permutation(E)]).ravel()))*1e6 for _ in range(3)])
    cm=cold.reshape(-1,10)[:,0]; cs=(AUC(y10[cm].ravel(),out10[cm].ravel())-AUC(y10[cm].ravel(),p510[cm].ravel()))*1e6
    print(f"{label}: g {gsel[(0,1)]:+.4f}/{gsel[(2,3)]:+.4f} | confirm std e-6 {np.round(res['std'],1)} mean {res['std'].mean():+.1f} | dw {np.round(res['dw'],1)} | aw {np.round(res['aw'],1)} | boot P {np.round(P,2)} | shuffle cost {cost:+.1f} (bar 2x = {2*cost:+.1f}) | cold-slice {cs:+.1f}")
    # d6 fixed at val g's mean and refit
    fr=np.repeat(fresh,10); b6=AUC(y6[fr],pb[fr]); fx=(AUC(y6[fr],(pb+gm*D6)[fr])-b6)*1e6
    gs6=gs; o=[]
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.repeat(np.isin(f6,sel)&fresh,10); mc=np.repeat(np.isin(f6,conf)&fresh,10); a=[AUC(y6[ms],(pb+g*D6)[ms]) for g in gs6]; g=gs6[int(np.argmax(a))]; o.append((g,(AUC(y6[mc],(pb+g*D6)[mc])-AUC(y6[mc],pb[mc]))*1e6))
    print(f"   d6 fresh (P5-like base): at val g {gm:+.4f} Δ {fx:+.1f}e-6 | d6-refit g {o[0][0]:+.4f}/{o[1][0]:+.4f} confirm {o[0][1]:+.1f}/{o[1][1]:+.1f}e-6")
gs=np.linspace(-0.06,0.06,49)
read(zv,z6,"(A) cdm full",gs); read(zv*cold,z6*cold6,"(B) cdm x 1[h_len<=2]",gs); read(zv*(~cold),z6*(~cold6),"(B') cdm x 1[h_len>2]",gs)
