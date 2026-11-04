"""R172b A2 true swap: replace P5 member box5_mnlx_g6s01_k16 by the twin-pretrained arm (paired control = re-run of the shipped member), Caruana-48 per train half, exact P5 form; d6 leg on the P5-like C6 base."""
import sys, json, multiprocessing as mp, hashlib; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, spearmanr
md5=lambda p: hashlib.md5(open(p,"rb").read()).hexdigest()[:8]
def need(p,m): assert md5(p)==m,(p,md5(p)); return np.load(p)
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); ev=r_ev[rows]; f=fold(ev); evs=ev.reshape(-1,10)[:,0]
X=np.load("dl/box3_r170_X_c4.npy").astype(float); names=json.load(open("dl/box3_r170_X_columns.json"))["columns"]; k=names.index("box5_mnlx_g6s01_k16")
NB=need("dl/box3_P5_nonblend_va.npy","0b9b8168").astype(float).ravel(); p5=np.load("dl/box2_PROBE_P5_va.npy")
arm=need("dl/box5_r172b_a2_pt_va.npy","e768e520").astype(float).ravel(); ctl=need("dl/box5_r172b_a2_ctl_va.npy","de752254").astype(float).ravel(); assert len(arm)==N==len(ctl)
print(f"A2 va: ctl vs P5's X column spearman {spearmanr(ctl,X[:,k])[0]:.6f}; arm vs ctl {spearmanr(arm,ctl)[0]:.5f}; alone AUC X-col {AUC(y,X[:,k]):.5f} ctl {AUC(y,ctl):.5f} arm {AUC(y,arm):.5f}",flush=True)
rn=lambda c: rankdata(c)/N; XP=np.column_stack([rn(X[:,j]) for j in range(29)])
def caruana(Xm,yy,steps=48):
    cnt=np.zeros(Xm.shape[1]); cur=np.zeros(len(yy))
    for t in range(steps):
        j=max(range(Xm.shape[1]),key=lambda j: AUC(yy,(cur*t+Xm[:,j])/(t+1))); cnt[j]+=1; cur=(cur*t+Xm[:,j])/(t+1)
    return cnt
variants={"P5":XP.copy()}
for nm,col in [("CTL",ctl),("ARM",arm)]:
    Xv=XP.copy(); Xv[:,k]=rn(col); variants[nm]=Xv
def job(a):
    nm,h=a; tr=np.isin(f,[(0,1),(2,3)][h]); return a,caruana(variants[nm][tr],y[tr])
jobs=[(nm,h) for nm in variants for h in (0,1)]
with mp.get_context("fork").Pool(6) as P: W=dict(P.map(job,jobs,chunksize=1))
pr=lambda c: norm.ppf(rankdata(c)/(len(c)+1))
S={}
for nm in variants:
    s=np.zeros(N)
    for h,conf in [(0,(2,3)),(1,(0,1))]:
        mc=np.isin(f,conf); w=W[(nm,h)]; s[mc]=(pr(variants[nm]@(w/w.sum()))+NB)[mc]
    S[nm]=s
wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy")
def per(a,b,wt=None): return [ (AUC(y[f==c],a[f==c],sample_weight=None if wt is None else wt[f==c])-AUC(y[f==c],b[f==c],sample_weight=None if wt is None else wt[f==c]))*1e6 for c in range(4)]
print("member's Caruana count (train{0,1}/train{2,3}): P5-col",[W[("P5",h)][k] for h in (0,1)],"CTL",[W[("CTL",h)][k] for h in (0,1)],"ARM",[W[("ARM",h)][k] for h in (0,1)])
for lab,a,b in [("ARM swap − CTL swap",S["ARM"],S["CTL"]),("ARM swap − P5 refit",S["ARM"],S["P5"]),("CTL swap − P5 refit",S["CTL"],S["P5"]),("P5 refit − shipped P5",S["P5"],p5)]:
    print(f"{lab:24s} per half e-6 std {np.round(per(a,b),1)} | dw {np.round(per(a,b,wd),1)} | aw {np.round(per(a,b,wa),1)}",flush=True)
# fixed-weight swap (P5's shipped counts, no refit): pure column effect
wP=np.array(json.load(open('dl/r170_final_weights.json'))['w_p5_control_all_c4'])
for nm in ("CTL","ARM"):
    s=pr(variants[nm]@(wP/wP.sum()))+NB; print(f"fixed shipped counts, {nm} column in place of the member (count {wP[k]}): Δ vs P5 shipped {((AUC(y,s)-AUC(y,p5))*1e6):+.1f}e-6, per half {np.round(per(s,p5),1)}")
# d6 leg
d6rows=need("dl/box5_d6_rows.npy","dec258b6"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10)
X6=need("dl/box3_r171_X_d6.npy","0feebc2e").astype(float); wv=wP; avail=~np.isnan(X6).any(0); assert avail[k]
a6=need("dl/box5_r172b_a2_pt_d6.npy","60766ea0").astype(float).ravel(); c6=need("dl/box5_r172b_a2_ctl_d6.npy","293453df").astype(float).ravel(); assert len(a6)==len(y6)
print(f"d6: ctl vs X6 column spearman {spearmanr(c6,X6[:,k])[0]:.6f}; arm vs ctl {spearmanr(a6,c6)[0]:.5f}; fresh alone AUC X6-col {AUC(y6[fresh],X6[fresh,k]):.5f} ctl {AUC(y6[fresh],c6[fresh]):.5f} arm {AUC(y6[fresh],a6[fresh]):.5f}")
offs=0.07*np.load("dl/box1_f24n_sig0_d6.npy")+0.02*np.load("dl/magpie_d6_r102.npy").ravel()+np.load("dl/box5_r95off_d6.npy").ravel()+0.034*np.load("dl/wolf_w6b_d6.npy")
def base6(col):
    X_=X6.copy(); X_[:,k]=rankdata(col)/len(col); return pr((X_[:,avail]*wv[avail]).sum(1)/wv[avail].sum())+offs
f6=fold(ev6); fr=fresh.reshape(-1,10)[:,0]
B={nm:base6(c) for nm,c in [("X6",X6[:,k]),("CTL",c6),("ARM",a6)]}
def per6(a,b): return [(AUC(y6.reshape(-1,10)[(f6==c)&fr].ravel(),a.reshape(-1,10)[(f6==c)&fr].ravel())-AUC(y6.reshape(-1,10)[(f6==c)&fr].ravel(),b.reshape(-1,10)[(f6==c)&fr].ravel()))*1e6 for c in range(4)]
for lab,a,b in [("d6 ARM − CTL",B["ARM"],B["CTL"]),("d6 ARM − X6 shipped",B["ARM"],B["X6"]),("d6 CTL − X6 shipped",B["CTL"],B["X6"])]:
    print(f"{lab:22s} fresh per half e-6 {np.round(per6(a,b),1)} | pooled {((AUC(y6[fresh],a[fresh])-AUC(y6[fresh],b[fresh]))*1e6):+.1f}")
print("== end A2")
