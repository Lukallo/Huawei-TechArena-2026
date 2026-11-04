import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score
C4=C0+4*86400; Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); ev=r_ev[rows].reshape(-1,10)[:,0]
p5=np.load("dl/box2_PROBE_P5_va.npy"); d=(e_ts[ev]-C4)/3600; f=fold(ev)
def gate(off,label,gs=np.linspace(-0.2,0.2,81)):
    off=np.repeat(off,10); off=(off-off.mean())/off.std(); out=[]
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.repeat(np.isin(f,sel),10); a=[roc_auc_score(y[ms],p5[ms]+g*off[ms]) for g in gs]; g=gs[int(np.argmax(a))]
        per=[roc_auc_score(y[np.repeat(f==c,10)],p5[np.repeat(f==c,10)]+g*off[np.repeat(f==c,10)])-roc_auc_score(y[np.repeat(f==c,10)],p5[np.repeat(f==c,10)]) for c in conf]; out.append((g,per))
    print(f"{label:40s} g {out[0][0]:+.3f}/{out[1][0]:+.3f} confirm e-5 {np.round(np.array(out[0][1])*1e5,1)} {np.round(np.array(out[1][1])*1e5,1)}")
gate(np.log1p(d),"event offset: log1p(delay h) on P5")
gate((d>48).astype(float),"event offset: delay>48h indicator")
# P5 event-mean by delay bin (is the score level shifted with delay?)
s10=p5.reshape(-1,10); hcv=hc[ev]
for a,b in [(0,8),(8,15.4),(15.4,31.5),(31.5,68.8),(68.8,200)]:
    m=(d>=a)&(d<b); print(f"delay {a}-{b}h: P5 event-mean {s10[m].mean():+.4f}, event-max {s10[m].max(1).mean():+.4f}, has-click {hcv[m].mean():.3f}, h_len mean {hl[ev][m].mean():.1f}")
E=dict(np.load("dl/data/data/eval.npz")); de=(E["e_ts"]-(C0+7*86400))/3600; hle=np.diff(E["h_off"]); n7=np.bincount(e_user,minlength=NU)[E["e_user"]]
for a,b in [(0,68.8),(68.8,120.9),(120.9,1e9)]:
    m=(de>=a)&(de<b); print(f"EVAL delay {a}-{b}h: share {m.mean():.3f}, h_len mean {hle[m].mean():.1f} (==20 {np.mean(hle[m]==20):.2f}, 0 {np.mean(hle[m]==0):.3f}), pre-cut events mean {n7[m].mean():.1f} median {np.median(n7[m]):.0f}, users with 0 train events {np.mean(n7[m]==0):.3f}")
