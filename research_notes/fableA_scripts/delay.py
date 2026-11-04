import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score
C4=C0+4*86400; Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows].reshape(-1,10)[:,0]
p5=np.load("dl/box2_PROBE_P5_va.npy"); d=(e_ts[ev]-C4)/3600; hcv=hc[ev]; y10=y.reshape(-1,10); s10=p5.reshape(-1,10)
E=dict(np.load("dl/data/data/eval.npz")); de=(E["e_ts"]-(C0+7*86400))/3600
bins=[0,8,15.4,31.5,68.8,120.9,1e9]
print("delay bin h | val share | eval share | has-click | P5 AUC in bin | within-AUC | event-mean has-click AUC")
for a,b in zip(bins[:-1],bins[1:]):
    m=(d>=a)&(d<b); me=(de>=a)&(de<b); r=np.repeat(m,10)
    if m.sum()<50: print(f"{a:6.1f}-{b:6.1f} | {m.mean():.3f} | {me.mean():.3f} | (val has {m.sum()} events)"); continue
    print(f"{a:6.1f}-{b:6.1f} | {m.mean():.3f} | {me.mean():.3f} | {hcv[m].mean():.3f} | {roc_auc_score(y[r],p5[r]):.4f} | {wauc(s10[m],y10[m]):.4f} | {roc_auc_score(hcv[m],s10[m].mean(1)):.4f}")
# pooled AUC if val were reweighted to eval's delay mix (event weights)
w=np.zeros(len(ev))
for a,b in zip(bins[:-1],bins[1:]):
    m=(d>=a)&(d<b); me=(de>=a)&(de<b); w[m]=me.mean()/max(m.mean(),1e-9) if m.sum()>=50 else 0
print("eval-delay-weighted P5 AUC:",roc_auc_score(y,p5,sample_weight=np.repeat(w,10)).round(5),"unweighted",roc_auc_score(y,p5).round(5))
