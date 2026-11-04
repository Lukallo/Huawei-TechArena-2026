import numpy as np, pandas as pd, sys; sys.path.insert(0,"work")
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score as AUC
E=dict(np.load("dl/data/data/eval.npz"))
p5=pd.read_csv("dl/box2_PROBE_P5.csv"); p9=pd.read_csv("dl/box2_PROBE_P9.csv"); p10=pd.read_csv("dl/box2_PROBE_P10.csv")
assert (p5.rowid.values==p9.rowid.values).all() and (p5.rowid.values==p10.rowid.values).all()
pos=pd.Series(np.arange(len(E["r_rowid"])),index=E["r_rowid"]).reindex(p5.rowid.values).values.astype(int); ev=E["r_ev"][pos]
N=len(p5); r5=rankdata(p5.predicted_probability.values)/N; r9=rankdata(p9.predicted_probability.values)/N; r10=rankdata(p10.predicted_probability.values)/N
def decomp(d,label):
    df=pd.DataFrame({"ev":ev,"d":d,"r5":r5}); g=df.groupby("ev"); dm=g.d.transform("mean"); dw=d-dm; r5w=r5-g.r5.transform("mean")
    b=np.dot(dw,r5w)/np.dot(r5w,r5w); perp=dw-b*r5w
    print(f"{label}: sd(d) {d.std():.4f} | between sd(event mean) {dm.std():.4f} | within sd {dw.std():.4f} | within slope on P5-within {b:+.3f} | orthogonal-within sd {perp.std():.4f} | aligned share of within var {1-perp.var()/dw.var():.2f}")
    return dm.std(),dw.std(),perp.std(),b
print("EVAL-side perturbation structure (rank-uniform units):")
s9=decomp(r9-r5,"P9 - P5"); s10=decomp(r10-r5,"P10 - P5"); sC=decomp(0.4*(r9-r5),"C=0.6P5+0.4P9 - P5 (=0.4 d9)")
rc=rankdata(0.6*r5+0.4*r9)/N; decomp(rc-r5,"rank(0.6P5+0.4P9) - P5 (after re-rank)")
# val-side cost calibration: P5_va in rank space + synthetic perturbation with matched between/within/orthogonal sds
T=np.load("dl/data/data/train.npz"); Z=np.load("dl/box_pool.npz"); rows=Z["va_rowidx"]; y=Z["y_va"].astype(int); evv=T["r_ev"][rows]
p5v=np.load("dl/box2_PROBE_P5_va.npy"); r5v=rankdata(p5v)/len(y); base=AUC(y,r5v); rng=np.random.default_rng(0)
Ev=len(y)//10
def cost(sb,sw,reps=6):
    out=[]
    for _ in range(reps):
        z=np.repeat(rng.standard_normal(Ev)*sb,10)+rng.standard_normal(len(y))*sw  # between + within(orthogonal) gaussian noise, no info
        out.append((AUC(y,r5v+z)-base)*1e6)
    return np.mean(out),np.std(out)
print("\nVAL cost calibration (P5_va rank-uniform + gaussian noise with matched sds, e-6):")
for label,(sb,sw,sp,b) in [("P10 structure (public was -48e-6)",s10),("P9 structure (public -39e-6)",s9),("C structure",sC)]:
    full=cost(sb,sw); orth=cost(sb,sp); print(f"  {label}: all-within-as-noise {full[0]:+.1f} (sd {full[1]:.1f}) | only orthogonal part as noise (aligned part = rescale) {orth[0]:+.1f}")
    # aligned part effect: rescaling P5's within spread by (1+b) -- measure
    df=pd.DataFrame({"ev":evv,"r":r5v}); rw=r5v-df.groupby("ev").r.transform("mean"); print(f"     rescale within by (1+{b:+.3f}): {((AUC(y,r5v+b*rw)-base)*1e6):+.1f}")
