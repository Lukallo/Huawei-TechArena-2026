"""F2 lag-GATED member swap in P5 (exact P5 form). MEMBER=<name in box3_r170_X_columns> NOLAG=path[,path...] (pool va order; several = seed files, rank-averaged) GATE=48
Swap the member's column by: no-lag where lag >= GATE h, shipped below (each part rank-normalised over ALL rows by stitching ranks: the gated column = rank of a
piecewise score where both pieces are put on the shipped column's quantile scale). Reads: (1) fixed shipped Caruana counts (pure column effect), (2) per-half Caruana-48 refit
(select/confirm), each on std / delay-w / activity-w, by lag slice, with per-half bootstrap P. d6 is all < 24 h, so the gated swap is identical there by construction (no d6 leg)."""
import sys, os, json, multiprocessing as mp; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm, spearmanr
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); ev=r_ev[rows]; f=fold(ev); fe=fold(ev.reshape(-1,10)[:,0])
lag=(e_ts[ev]-(C0+4*86400))/3600; G=float(os.environ.get("GATE",48)); gate=lag>=G
X=np.load("dl/box3_r170_X_c4.npy").astype(float); names=json.load(open("dl/box3_r170_X_columns.json"))["columns"]; k=names.index(os.environ["MEMBER"])
NB=np.load("dl/box3_P5_nonblend_va.npy").astype(float).ravel(); p5=np.load("dl/box2_PROBE_P5_va.npy").astype(float)
wP=np.array(json.load(open("dl/r170_final_weights.json"))["w_p5_control_all_c4"]); wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy")
nl=np.mean([rankdata(np.load(p).astype(float).ravel())/N for p in os.environ["NOLAG"].split(",")],0); assert len(nl)==N
ship=X[:,k]; q=np.sort(ship)
nlq=np.quantile(ship, rankdata(nl)/(N+1))            # no-lag on the shipped column's value scale (rank-preserving)
gated=np.where(gate, nlq, ship)
print(f"member {names[k]} (P5 count {wP[k]}/48 = {wP[k]/48:.3f}); gate lag >= {G} h: {gate.mean():.3f} of rows | Spearman nolag vs shipped {spearmanr(nl,ship)[0]:.5f}")
for lo,hi in [(0,24),(24,48),(48,72)]:
    m=(lag>=lo)&(lag<hi); print(f"  member alone AUC {lo}-{hi}h: shipped {AUC(y[m],ship[m]):.5f} nolag {AUC(y[m],nl[m]):.5f} ({(AUC(y[m],nl[m])-AUC(y[m],ship[m]))*1e6:+.0f}e-6) | gated {AUC(y[m],gated[m]):.5f}")
print(f"  member alone ALL: shipped {AUC(y,ship):.6f} nolag {AUC(y,nl):.6f} gated {AUC(y,gated):.6f} ({(AUC(y,gated)-AUC(y,ship))*1e6:+.1f}e-6)")
rn=lambda c: rankdata(c)/N; pr=lambda c: norm.ppf(rankdata(c)/(len(c)+1))
XP=np.column_stack([rn(X[:,j]) for j in range(X.shape[1])]); XG=XP.copy(); XG[:,k]=rn(gated)
def per(a,b,w=None,m=None):
    out=[]
    for c in range(4):
        mm=(f==c) if m is None else ((f==c)&m)
        out.append((AUC(y[mm],a[mm],sample_weight=None if w is None else w[mm])-AUC(y[mm],b[mm],sample_weight=None if w is None else w[mm]))*1e6)
    return np.array(out)
def boot(a,b,B=300):
    y10=y.reshape(-1,10); a10=a.reshape(-1,10); b10=b.reshape(-1,10); P=[]
    for h in range(4):
        r=np.random.default_rng(h); idx=np.where(fe==h)[0]; P.append(np.mean([(lambda s_: AUC(y10[s_].ravel(),a10[s_].ravel())-AUC(y10[s_].ravel(),b10[s_].ravel()))(r.choice(idx,len(idx)))>0 for _ in range(B)]))
    return np.round(P,2)
s0=pr(XP@(wP/wP.sum()))+NB; s1=pr(XG@(wP/wP.sum()))+NB
print(f"(1) FIXED P5 counts: rebuild {AUC(y,s0):.6f} (P5 {AUC(y,p5):.6f}); gated swap Δ all {(AUC(y,s1)-AUC(y,s0))*1e6:+.1f}e-6 halves {np.round(per(s1,s0),1)} | dw {np.round(per(s1,s0,wd),1)} aw {np.round(per(s1,s0,wa),1)} | lag>=G slice {np.round(per(s1,s0,None,gate),0)} | boot P {boot(s1,s0)}")
def caruana(Xm,yy,steps=48):
    cnt=np.zeros(Xm.shape[1]); cur=np.zeros(len(yy))
    for t in range(steps):
        j=max(range(Xm.shape[1]),key=lambda j: AUC(yy,(cur*t+Xm[:,j])/(t+1))); cnt[j]+=1; cur=(cur*t+Xm[:,j])/(t+1)
    return cnt
if not os.environ.get("NOREFIT"):
    V={"P5":XP,"G":XG}
    def job(a): nm,h=a; tr=np.isin(f,[(0,1),(2,3)][h]); return a,caruana(V[nm][tr],y[tr])
    with mp.get_context("fork").Pool(4) as Pp: W=dict(Pp.map(job,[(nm,h) for nm in V for h in (0,1)],chunksize=1))
    S={}
    for nm in V:
        sc=np.zeros(N)
        for h,conf in [(0,(2,3)),(1,(0,1))]:
            mc=np.isin(f,conf); w=W[(nm,h)]; sc[mc]=(pr(V[nm]@(w/w.sum()))+NB)[mc]
        S[nm]=sc
    print(f"(2) REFIT per half: member count P5-col {[W[('P5',h)][k] for h in (0,1)]} gated {[W[('G',h)][k] for h in (0,1)]} | Δ halves {np.round(per(S['G'],S['P5']),1)} | dw {np.round(per(S['G'],S['P5'],wd),1)} aw {np.round(per(S['G'],S['P5'],wa),1)} | lag>=G slice {np.round(per(S['G'],S['P5'],None,gate),0)} | boot P {boot(S['G'],S['P5'])}")
print("== end")
