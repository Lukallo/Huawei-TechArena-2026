"""L22B30 as a fixed-g offset rider on RAY: val (all halves, std/dw/aw, event-shuffle cost, leg-5 bar) and fresh-d6 on the RAY d6 base, for a pre-registrable fixed g."""
import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
exec(open("work/crowd_read.py").read().split("c=np.load")[0])   # ray (val), f, y, wd, wa
L="dl/l22/data/"; v=np.load(L+"r8/d6/lev2_L22B30_va.npy").astype(float).ravel(); z=(v-v.mean())/v.std(); zp=norm.ppf(rankdata(v)/(len(v)+1))
print(f"L22B30 va: sd-standardised z vs probit-rank z corr {np.corrcoef(z,zp)[0,1]:.4f}; within-event sd of z {z.reshape(-1,10).std(1).mean():.3f}")
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; evs=ev.reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10); f6=np.repeat(fold(ev6),10)
rayd=np.load("dl/ray_d6_base.npy"); d6=np.load(L+"r8/d6/lev2_L22B30_d6.npy").astype(float).ravel(); z6=(d6-v.mean())/v.std()
rng=np.random.default_rng(0); sh=z.reshape(-1,10)[rng.permutation(len(z)//10)].ravel(); sh6=z6.reshape(-1,10)[rng.permutation(len(z6)//10)].ravel()
b=AUC(y,ray); bw=AUC(y,ray,sample_weight=wd); ba=AUC(y,ray,sample_weight=wa); b6=AUC(y6[fresh],rayd[fresh])
print("g      | val std pooled [halves]            | dw     | aw     | val shuffle cost | bar 2·.08·g² | d6 fresh pooled [halves]          | d6 cost")
for g in [0.005,0.01,0.012,0.015,0.02,0.025,0.03]:
    a=ray+g*z; per=[(AUC(y[f==k],a[f==k])-AUC(y[f==k],ray[f==k]))*1e6 for k in range(4)]
    a6=rayd+g*z6; per6=[(AUC(y6[fresh&(f6==k)],a6[fresh&(f6==k)])-AUC(y6[fresh&(f6==k)],rayd[fresh&(f6==k)]))*1e6 for k in range(4)]
    print(f"{g:.3f} | {(AUC(y,a)-b)*1e6:+6.1f} {np.round(per,0)} | {(AUC(y,a,sample_weight=wd)-bw)*1e6:+6.1f} | {(AUC(y,a,sample_weight=wa)-ba)*1e6:+6.1f} | {(AUC(y,ray+g*sh)-b)*1e6:+6.1f} | {2*0.08*g*g*1e6:+5.1f} | {(AUC(y6[fresh],a6[fresh])-b6)*1e6:+6.1f} {np.round(per6,0)} | {(AUC(y6[fresh],(rayd+g*sh6)[fresh])-b6)*1e6:+6.1f}")
