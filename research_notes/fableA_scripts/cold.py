import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); N=len(y); ev=r_ev[rows]; evs=ev.reshape(-1,10)[:,0]; u=e_user[evs]
p5=np.load("dl/box2_PROBE_P5_va.npy"); C4=C0+4*86400; f=fold(ev); wd=np.load("dl/vincent_delayw_va.npy"); wa=np.load("dl/butch_actw4d_fine_va.npy")
n0=np.repeat(np.bincount(e_user[e_ts<C4],minlength=NU)[u],10); hlen=np.repeat(hl[evs],10)
w=p5-np.repeat(p5.reshape(-1,10).mean(1),10)
rng=np.random.default_rng(0)
def gate(off,label,gs=np.linspace(-0.3,0.3,61)):
    off=(off-off.mean())/off.std(); out=[]
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=np.isin(f,sel); a=[AUC(y[ms],p5[ms]+g*off[ms]) for g in gs]; g=gs[int(np.argmax(a))]
        per={tag:[(AUC(y[f==c],p5[f==c]+g*off[f==c],sample_weight=None if wt is None else wt[f==c])-AUC(y[f==c],p5[f==c],sample_weight=None if wt is None else wt[f==c]))*1e6 for c in conf] for tag,wt in [("std",None),("dw",wd),("aw",wa)]}
        # cost: event-shuffle the column at that g
        z10=off.reshape(-1,10); sh=z10[rng.permutation(len(z10))].ravel(); cost=np.mean([(AUC(y[f==c],p5[f==c]+g*sh[f==c])-AUC(y[f==c],p5[f==c]))*1e6 for c in conf])
        out.append((g,per,cost))
    print(f"{label:46s} g {out[0][0]:+.3f}/{out[1][0]:+.3f} | confirm std {np.round(out[0][1]['std'],1)} {np.round(out[1][1]['std'],1)} | dw {np.round(out[0][1]['dw'],1)} {np.round(out[1][1]['dw'],1)} | aw {np.round(out[0][1]['aw'],1)} {np.round(out[1][1]['aw'],1)} | shuffle cost {out[0][2]:+.1f}/{out[1][2]:+.1f} e-6",flush=True)
cold=(n0<=2).astype(float); print("cold rows share",cold.mean().round(3))
gate(w*cold,"within-temp x 1[n0<=2]")
gate(w*(hlen<=4),"within-temp x 1[h_len<=4]")
gate(w*(n0>=11),"within-temp x 1[n0>=11] (heavy, control)")
gate(cold,"level x 1[n0<=2]")
gate(w*np.log1p(n0),"within-temp x log1p(n0) (continuous)")
