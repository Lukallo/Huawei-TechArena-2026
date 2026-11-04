import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.special import logsumexp
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); evs=r_ev[rows].reshape(-1,10)[:,0]
s=np.load("dl/box5_BL22_va.npy").astype(float)
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fr_e=~np.isin(ev6,evs)
s6=np.load("dl/box3_BL22_d6_base.npy").astype(float)
lse=lambda x,a: logsumexp(a*x.reshape(-1,10),axis=1)
zv=lse(s,1.0); m,sd=zv.mean(),zv.std(); z6=(lse(s6,1.0)-m)/sd; zve=(zv-m)/sd
Y6=y6.reshape(-1,10); S6=s6.reshape(-1,10); idx=np.where(fr_e)[0]; rng=np.random.default_rng(3)
for g in [-0.005,-0.01]:
    C6=S6+g*z6[:,None]; out=[]
    for _ in range(300):
        b=rng.choice(idx,len(idx)); out.append((AUC(Y6[b].ravel(),C6[b].ravel())-AUC(Y6[b].ravel(),S6[b].ravel()))*1e6)
    out=np.array(out); print(f"d6 fresh g {g}: boot mean {out.mean():+.1f} sd {out.std():.1f} P(>0) {np.mean(out>0):.3f} p10 {np.percentile(out,10):+.1f}")
# val bootstrap at the same g, for symmetry
Yv=y.reshape(-1,10); Sv=s.reshape(-1,10); iv=np.arange(len(Yv))
for g in [-0.005,-0.01]:
    Cv=Sv+g*zve[:,None]; out=[]
    for _ in range(300):
        b=rng.choice(iv,len(iv)); out.append((AUC(Yv[b].ravel(),Cv[b].ravel())-AUC(Yv[b].ravel(),Sv[b].ravel()))*1e6)
    out=np.array(out); print(f"val g {g}: boot mean {out.mean():+.1f} sd {out.std():.1f} P(>0) {np.mean(out>0):.3f}")
# where does the d6 gain come from: by base event-max quintile
em=S6.max(1); q=np.quantile(em[fr_e],[0.2,0.4,0.6,0.8]); bins=np.digitize(em,q)
hc6=Y6.sum(1)>0; hcv=Yv.sum(1)>0
print("has-click rate fresh d6 vs val:", hc6[fr_e].mean().round(4), hcv.mean().round(4), "| mean LSE z d6 fresh vs val:", z6[fr_e].mean().round(3), zve.mean().round(3))
print("event has-click AUC of z (higher LSE -> more likely click?): d6", AUC(hc6[fr_e],z6[fr_e]).round(4), "val", AUC(hcv,zve).round(4), "| of event-mean s: d6", AUC(hc6[fr_e],S6[fr_e].mean(1)).round(4), "val", AUC(hcv,Sv.mean(1)).round(4))
