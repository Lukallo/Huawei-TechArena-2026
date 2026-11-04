"""Independent rebuild of B+L22 / C+L22 (raymond's declared recipe: out = rank/(n+1) of probit_rank(CSV) + 0.79*g*z_ev, z from val-clipped stats, g 0.010, '%.7f'), own code."""
import sys, csv, hashlib, numpy as np
from scipy.stats import norm, rankdata, spearmanr
def readcsv(p):
    ids=[];v=[]
    with open(p) as fh:
        r=csv.reader(fh); next(r)
        for a,b in r: ids.append(a); v.append(float(b))
    return np.array(ids),np.array(v)
va=np.load("dl/l22/data/r8/d6/lev2_L22B30_va.npy").astype(float).ravel(); ev=np.load("dl/l22/data/r8/d6/lev2_L22B30_ev.npy").astype(float).ravel()
lo,hi=np.percentile(va,[0.1,99.9]); vc=np.clip(va,lo,hi); z=(np.clip(ev,lo,hi)-vc.mean())/vc.std()
Z=np.load("dl/box_pool.npz"); evr=Z["ev_rowid"].astype(str)
for base,want,out in [("dl/box2_RAY_P11cx125_mJ6h.csv","f6d59085","dl/tyler_B_L22.csv"),("dl/box2_RAY_P11cx150_mJ6h.csv","1211c71e","dl/tyler_C_L22.csv")]:
    ids,p0=readcsv(base); n=len(p0); assert n==529390==len(ev) and (ids==evr).all()
    s=norm.ppf((rankdata(p0)-0.5)/n)+0.79*0.010*z; r=rankdata(s,method="ordinal"); p=r/(n+1.0)
    with open(out,"w",newline="") as fh:
        w=csv.writer(fh,lineterminator="\n"); w.writerow(["rowid","predicted_probability"])
        for a,b in zip(ids,p): w.writerow([a,"%.7f"%b])
    m=hashlib.md5(open(out,"rb").read()).hexdigest()
    print(f"{base.split('/')[-1]} + L22@0.010 -> md5 {m[:8]} (posted {want}) {'MATCH' if m.startswith(want) else 'MISMATCH'} | spearman vs base {spearmanr(p,p0)[0]:.6f} | unique {len(set(p))==n} | range ({p.min():.7f},{p.max():.7f})")
