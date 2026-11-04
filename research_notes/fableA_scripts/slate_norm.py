"""Two one-parameter structural checks on the shipped line (RAY+L22@.01): (i) slate-strength offset z_e = LSE_slate(base) (MNL renormalisation, between-event);
(ii) within/between balance: s' = mean_e + lam*(s - mean_e). Val select/confirm on house halves + d6 fresh."""
import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.special import logsumexp
exec(open("work/crowd_read.py").read().split("c=np.load")[0])
L="dl/l22/data/r8/d6/"; lv=np.load(L+"lev2_L22B30_va.npy").astype(float); base=ray+0.01*(lv-lv.mean())/lv.std()
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; evs=ev.reshape(-1,10)[:,0]; fresh=np.repeat(~np.isin(ev6,evs),10); f6=np.repeat(fold(ev6),10)
l6=np.load(L+"lev2_L22B30_d6.npy").astype(float); b6=np.load("dl/ray_d6_base.npy")+0.01*(l6-lv.mean())/lv.std()
def lse(s,a=1.0): s10=s.reshape(-1,10); return np.repeat(logsumexp(a*s10,axis=1),10)
def within(s,lam): s10=s.reshape(-1,10); m=s10.mean(1,keepdims=True); return (m+lam*(s10-m)).ravel()
bb=AUC(y,base); bb6=AUC(y6[fresh],b6[fresh])
print(f"base val {bb:.6f}, d6 fresh {bb6:.6f}; sd of LSE_e {lse(base).std():.3f}; between-event sd of base {base.reshape(-1,10).mean(1).std():.3f}, within sd {base.reshape(-1,10).std(1).mean():.3f}")
for a in [0.5,1.0,2.0]:
    z=lse(base,a); z=(z-z.mean())/z.std(); z6=lse(b6,a); z6=(z6-z6.mean())/z6.std()
    for g in [-0.04,-0.02,-0.01,0.01,0.02,0.04]:
        s=base+g*z; print(f"LSE a {a} g {g:+.2f}: val {(AUC(y,s)-bb)*1e6:+7.1f} halves {np.round([(AUC(y[f==k],s[f==k])-AUC(y[f==k],base[f==k]))*1e6 for k in range(4)],0)} | d6 {(AUC(y6[fresh],(b6+g*z6)[fresh])-bb6)*1e6:+7.1f}")
for lam in [0.9,0.95,1.05,1.1,1.2]:
    s=within(base,lam); s6=within(b6,lam); print(f"within lam {lam}: val {(AUC(y,s)-bb)*1e6:+7.1f} halves {np.round([(AUC(y[f==k],s[f==k])-AUC(y[f==k],base[f==k]))*1e6 for k in range(4)],0)} | d6 {(AUC(y6[fresh],s6[fresh])-bb6)*1e6:+7.1f}")
