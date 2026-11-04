"""C2 carry (fable5_carry_d6, user's P5 residual at their day-4 val event) as a rider on the d6 base, d6-only (no val leg possible by construction)."""
import sys; sys.path.insert(0,"work"); from common import *
from sklearn.metrics import roc_auc_score as AUC
Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; evs=r_ev[rows].reshape(-1,10)[:,0]
d6rows=np.load("dl/box5_d6_rows.npy"); y6=np.load("dl/box5_d6_y.npy").astype(int); ev6=r_ev[d6rows].reshape(-1,10)[:,0]; fresh=~np.isin(ev6,evs); fr=np.repeat(fresh,10); f6=fold(ev6)
L="dl/l22/data/r8/d6/"; S="dl/srs5/data/r8/d6/lev3/"
def z6(va_p,d6_p):
    v=np.load(va_p).astype(float).ravel(); d=np.load(d6_p).astype(float).ravel(); m,s=v.mean(),v.std(); lo,hi=np.percentile((v-m)/s,[0.1,99.9]); return np.clip((d-m)/s,lo,hi)
rayd=np.load("dl/ray_d6_base.npy"); bases={"RAY+L22@.01":rayd+0.01*z6(L+"lev2_L22B30_va.npy",L+"lev2_L22B30_d6.npy"),"RAY+SRS5@.01":rayd+0.01*z6(S+"lev3_SRS5_va.npy",S+"lev3_SRS5_d6.npy")}
c=np.load("dl/srs5/data/fable5_carry_d6.npy").astype(float).ravel(); assert len(c)==len(y6); nz=c!=0
c10=c.reshape(-1,10); print(f"carry d6: nonzero rows {nz.mean():.3f} (fresh {nz[fr].mean():.3f}); constant within event {np.all(c10==c10[:,:1])}; mean {c[nz].mean():+.4f} sd {c[nz].std():.4f}; user-level: users with nonzero {len(np.unique(r_user[d6rows][nz]))}")
zc=(c-c[nz].mean())/c[nz].std()*nz  # standardise on the nonzero rows, keep zeros
u6=r_user[d6rows]
for bn,b in bases.items():
    bb=AUC(y6[fr],b[fr])
    for w in [-0.005,-0.010,-0.015,-0.02,+0.01]:
        a=b+w*zc; per=[(AUC(y6[fr&np.repeat(f6==k,10)],a[fr&np.repeat(f6==k,10)])-AUC(y6[fr&np.repeat(f6==k,10)],b[fr&np.repeat(f6==k,10)]))*1e6 for k in range(4)]
        print(f"{bn}: w {w:+.3f} d6 fresh {(AUC(y6[fr],a[fr])-bb)*1e6:+.1f}e-6 halves {np.round(per,0)} | nonzero-slice {(AUC(y6[fr&nz],a[fr&nz])-AUC(y6[fr&nz],b[fr&nz]))*1e6:+.1f}")
    # select/confirm inside d6
    gs=np.linspace(-0.04,0.02,31); out=np.zeros(len(y6))
    for sel,conf in [((0,1),(2,3)),((2,3),(0,1))]:
        ms=fr&np.repeat(np.isin(f6,sel),10); mc=np.repeat(np.isin(f6,conf),10); g=gs[int(np.argmax([AUC(y6[ms],(b+g*zc)[ms]) for g in gs]))]; out[mc]=(b+g*zc)[mc]; print(f"   select {sel}: w {g:+.3f}", end="")
    print(f" | confirm halves {np.round([(AUC(y6[fr&np.repeat(f6==k,10)],out[fr&np.repeat(f6==k,10)])-AUC(y6[fr&np.repeat(f6==k,10)],b[fr&np.repeat(f6==k,10)]))*1e6 for k in range(4)],0)}")
