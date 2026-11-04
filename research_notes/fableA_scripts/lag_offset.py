"""Is the F2 long-lag gain a between-event LEVEL shift on the shipped blend? Offsets on B+L22 val (box5_BL22_va 80d4e368): cand = s + g*f(lag), f in {1[lag>=48h], 1[lag>=24h], lag/24}.
g picked per select pair, confirm other; per-lag-slice deltas; the within-slice ordering is untouched by construction, so any gain is between-event."""
import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows]; f=fold(ev); fe=fold(ev.reshape(-1,10)[:,0])
s=np.load("dl/box5_BL22_va.npy").astype(float); lag=(e_ts[ev]-(C0+4*86400))/3600
wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy")
print(f"base {AUC(y,s):.6f}; share lag<24 {np.mean(lag<24):.3f} 24-48 {np.mean((lag>=24)&(lag<48)):.3f} >=48 {np.mean(lag>=48):.3f}")
for lo,hi in [(0,24),(24,48),(48,72)]:
    m=(lag>=lo)&(lag<hi); print(f"  slice {lo}-{hi}h: click rate {y[m].mean():.4f}, mean base score {s[m].mean():+.4f}, slice AUC {AUC(y[m],s[m]):.5f}")
d=lambda c,m=None,w=None: (AUC(y[m] if m is not None else y, (c[m] if m is not None else c), sample_weight=None if w is None else (w[m] if m is not None else w))-AUC(y[m] if m is not None else y,(s[m] if m is not None else s),sample_weight=None if w is None else (w[m] if m is not None else w)))*1e6
gs=np.round(np.arange(-0.3,0.3001,0.01),3)
for nm,x in [("1[lag>=48]",(lag>=48).astype(float)),("1[lag>=24]",(lag>=24).astype(float)),("lag/24",lag/24)]:
    out=np.zeros_like(s); gg=[]
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f,sel); g=gs[int(np.argmax([AUC(y[ms],s[ms]+g*x[ms]) for g in gs]))]; gg.append(g); mc=np.isin(f,conf); out[mc]=(s+g*x)[mc]
    print(f"{nm:11s}: g {gg[0]:+.2f}/{gg[1]:+.2f} | confirm halves {np.round([d(out,f==k) for k in range(4)],1)} | pooled {d(out):+.1f} dw {d(out,None,wd):+.1f} aw {d(out,None,wa):+.1f}")
    for g in [-0.1,-0.05,0.05,0.1]:
        print(f"     fixed g {g:+.2f}: pooled {d(s+g*x):+6.1f} halves {np.round([d(s+g*x,f==k) for k in range(4)],0)}")
