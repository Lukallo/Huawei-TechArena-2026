"""F2 lag-GATED swap on the SHIPPED B+L22 blend (box5_BL22_va 80d4e368). Members swapped to no-lag only where lag >= GATE h after C4 (no-lag put on the shipped
column's value scale), P5 rebuilt with its FIXED Caruana counts + non-blend part, then transplanted: new = BL22 + pr(P5_gated) - pr(P5_rebuilt) (raymond's assembler).
Reads per arm: pooled / 4 house halves / delay-w / activity-w / lag>=GATE slice / per-half bootstrap P (300)."""
import sys, os, json, hashlib; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
md5=lambda p: hashlib.md5(open(p,"rb").read()).hexdigest()[:8]; assert md5("dl/box5_BL22_va.npy")=="80d4e368"
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); ev=r_ev[rows]; f=fold(ev); fe=fold(ev.reshape(-1,10)[:,0])
lag=(e_ts[ev]-(C0+4*86400))/3600; G=float(os.environ.get("GATE",48)); gate=lag>=G
X=np.load("dl/box3_r170_X_c4.npy").astype(float); names=json.load(open("dl/box3_r170_X_columns.json"))["columns"]
NB=np.load("dl/box3_P5_nonblend_va.npy").astype(float).ravel(); wP=np.array(json.load(open("dl/r170_final_weights.json"))["w_p5_control_all_c4"])
wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy"); BL=np.load("dl/box5_BL22_va.npy").astype(float)
NL={"box5_r18j40dk16s4":["dl/j40d_nolag_va_pool.npy"],"box6_j26k24r18gs4":["dl/box6_j26k24r18g_nolag_va_seed0_pool.npy","dl/box6_j26k24r18g_nolag_va_seed1_pool.npy"],"box3_i2c_r18gb1_g6s4":["dl/i2c_nolag_va_pool.npy"]}
rn=lambda c: rankdata(c)/N; pr=lambda c: norm.ppf(rankdata(c)/(len(c)+1))
XP=np.column_stack([rn(X[:,j]) for j in range(X.shape[1])]); s0=pr(XP@(wP/wP.sum()))+NB
def gated_col(m):
    k=names.index(m); nl=np.mean([rankdata(np.load(p).astype(float).ravel())/N for p in NL[m]],0); return k, np.where(gate, np.quantile(X[:,k], rankdata(nl)/(N+1)), X[:,k])
def per(a,b,w=None,m=None):
    return np.array([(AUC(y[(f==c)&(m if m is not None else True)],a[(f==c)&(m if m is not None else True)],sample_weight=None if w is None else w[(f==c)&(m if m is not None else True)])-AUC(y[(f==c)&(m if m is not None else True)],b[(f==c)&(m if m is not None else True)],sample_weight=None if w is None else w[(f==c)&(m if m is not None else True)]))*1e6 for c in range(4)])
def boot(a,b,B=300):
    y10=y.reshape(-1,10); a10=a.reshape(-1,10); b10=b.reshape(-1,10); P=[]
    for h in range(4):
        r=np.random.default_rng(h); idx=np.where(fe==h)[0]; P.append(np.mean([(lambda s_: AUC(y10[s_].ravel(),a10[s_].ravel())-AUC(y10[s_].ravel(),b10[s_].ravel()))(r.choice(idx,len(idx)))>0 for _ in range(B)]))
    return np.round(P,2)
print(f"B+L22 val {AUC(y,BL):.6f}; gate lag >= {G} h covers {gate.mean():.3f} of val rows; P5 rebuild {AUC(y,s0):.6f}")
arms=[[m] for m in NL]+[list(NL)]
for arm in arms:
    XG=XP.copy()
    for m in arm: k,c=gated_col(m); XG[:,k]=rn(c)
    s1=pr(XG@(wP/wP.sum()))+NB; new=BL+(s1-s0)
    tot=(AUC(y,new)-AUC(y,BL))*1e6; sl=(AUC(y[gate],new[gate])-AUC(y[gate],BL[gate]))*1e6
    print(f"{'+'.join(a.split('_')[1] for a in arm):30s} w {sum(wP[names.index(m)] for m in arm)/48:.3f} | B+L22 Δ {tot:+6.1f} halves {np.round(per(new,BL),1)} | dw {np.round(per(new,BL,wd),1)} aw {np.round(per(new,BL,wa),1)} | lag>=G slice {sl:+6.1f} | boot P {boot(new,BL)}",flush=True)
