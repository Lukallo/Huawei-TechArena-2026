"""Slate LSE renormalisation offset on the SHIPPED B+L22 bases (val box5_BL22_va 80d4e368, d6 box3_BL22_d6_base 92290a79; probit-rank scale).
z_e = standardised log sum_j exp(a*s_j) over the event's 10 rows; cand = s + g*z_e. g picked per select pair on val AND (separately) on d6 fresh; confirm on other pair; shuffle cost."""
import sys, hashlib; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
from scipy.special import logsumexp
md5=lambda p: hashlib.md5(open(p,"rb").read()).hexdigest()[:8]
assert md5("dl/box5_BL22_va.npy")=="80d4e368" and md5("dl/box3_BL22_d6_base.npy")=="92290a79"
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows]; evs=ev.reshape(-1,10)[:,0]; f=fold(ev); fe=fold(evs)
wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy")
s=np.load("dl/box5_BL22_va.npy").astype(float)
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fr_e=~np.isin(ev6,evs); fr=np.repeat(fr_e,10); f6=np.repeat(fold(ev6),10)
s6=np.load("dl/box3_BL22_d6_base.npy").astype(float)
print(f"base val {AUC(y,s):.6f} (box5 0.819550) | d6 fresh {AUC(y6[fr],s6[fr]):.6f} (box3 0.844307), fresh events {fr_e.sum()}")
def lse(x,a): return np.repeat(logsumexp(a*x.reshape(-1,10),axis=1),10)
rng=np.random.default_rng(7)
def dlt(yy,a_,b_,m,w=None): return (AUC(yy[m],a_[m],sample_weight=None if w is None else w[m])-AUC(yy[m],b_[m],sample_weight=None if w is None else w[m]))*1e6
gs=np.round(np.arange(-0.04,0.0201,0.0025),4)
for a in [0.5,1.0,2.0]:
    zv=lse(s,a); m_,sd_=zv.mean(),zv.std(); zv=(zv-m_)/sd_; z6=(lse(s6,a)-m_)/sd_   # d6 standardised with VAL constants (as the ev column will be)
    print(f"--- a {a}: corr(z, event-mean of s) val {np.corrcoef(zv,np.repeat(s.reshape(-1,10).mean(1),10))[0,1]:.3f}; z6 mean {z6.mean():+.3f} sd {z6.std():.3f}")
    for g in [-0.02,-0.015,-0.01,-0.005]:
        c=s+g*zv; c6=s6+g*z6; sh=zv.reshape(-1,10)[rng.permutation(len(zv)//10)].ravel()
        print(f"  g {g:+.4f}: val {dlt(y,c,s,np.ones(len(y),bool)):+6.1f} halves {np.round([dlt(y,c,s,f==k) for k in range(4)],0)} dw {dlt(y,c,s,np.ones(len(y),bool),wd):+6.1f} aw {dlt(y,c,s,np.ones(len(y),bool),wa):+6.1f} | shuffle {dlt(y,s+g*sh,s,np.ones(len(y),bool)):+6.1f} | d6 fresh {dlt(y6,c6,s6,fr):+6.1f} halves {np.round([dlt(y6,c6,s6,fr&(f6==k)) for k in range(4)],0)}")
    # g selected on d6 fresh select pair, confirmed on the other d6 pair (the later-cut read, no val)
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=fr&np.isin(f6,sel); g=gs[int(np.argmax([AUC(y6[ms],(s6+g*z6)[ms]) for g in gs]))]
        print(f"  d6-internal: g on {sel} {g:+.4f} -> confirm {conf} {[round(dlt(y6,s6+g*z6,s6,fr&(f6==k)),1) for k in conf]} | same g on val pooled {dlt(y,s+g*zv,s,np.ones(len(y),bool)):+.1f}")
