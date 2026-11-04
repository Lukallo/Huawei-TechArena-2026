import sys, json; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.stats import norm
exec(open("work/crowd_read.py").read().split("c=np.load")[0])
L="dl/l22/data/"; v=np.load(L+"r8/d6/lev2_L22B30_va.npy").astype(float).ravel(); z=(v-v.mean())/v.std()
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; evs=ev.reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10); f6=np.repeat(fold(ev6),10)
rayd=np.load("dl/ray_d6_base.npy"); d6=np.load(L+"r8/d6/lev2_L22B30_d6.npy").astype(float).ravel(); z6=(d6-v.mean())/v.std()
cen=lambda x: x-np.repeat(x.reshape(-1,10).mean(1),10); zc=cen(z); z6c=cen(z6); zb=z-zc
rng=np.random.default_rng(0); P=rng.permutation(len(z)//10); P6=rng.permutation(len(z6)//10); sh=lambda x: x.reshape(-1,10)[P].ravel(); sh6=lambda x: x.reshape(-1,10)[P6].ravel()
b=AUC(y,ray); b6=AUC(y6[fresh],rayd[fresh]); bw=AUC(y,ray,sample_weight=wd)
print(f"between-event share of var(z): {zb.var()/z.var():.3f}; between part alone on RAY at g .01: {(AUC(y,ray+0.01*zb)-b)*1e6:+.1f}e-6 (cost of shuffled between part {(AUC(y,ray+0.01*sh(zb))-b)*1e6:+.1f})")
print("g     | WITHIN-CENTRED: val pooled [halves] | dw | val cost | d6 fresh pooled [halves] | d6 cost")
for g in [0.005,0.01,0.012,0.015,0.02]:
    a=ray+g*zc; per=[(AUC(y[f==k],a[f==k])-AUC(y[f==k],ray[f==k]))*1e6 for k in range(4)]
    a6=rayd+g*z6c; per6=[(AUC(y6[fresh&(f6==k)],a6[fresh&(f6==k)])-AUC(y6[fresh&(f6==k)],rayd[fresh&(f6==k)]))*1e6 for k in range(4)]
    print(f"{g:.3f} | {(AUC(y,a)-b)*1e6:+6.1f} {np.round(per,0)} | {(AUC(y,a,sample_weight=wd)-bw)*1e6:+6.1f} | {(AUC(y,ray+g*sh(zc))-b)*1e6:+6.1f} | {(AUC(y6[fresh],a6[fresh])-b6)*1e6:+6.1f} {np.round(per6,0)} | {(AUC(y6[fresh],(rayd+g*sh6(z6c))[fresh])-b6)*1e6:+6.1f}")
