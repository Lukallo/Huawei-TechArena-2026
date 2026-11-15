import numpy as np, pandas as pd, sys
from math import erf, sqrt
I="/home/user/ta/data/r2in"; L="/home/user/ta/data/r2lab/phase-2-round-2-labels.csv"
x=pd.read_csv(f"{I}/x_pred.csv"); lab=pd.read_csv(L)
ev=lab.groupby("event_id").agg(user_id=("user_id","first"),timestamp=("timestamp","first"),clicked=("clicked","max"))
ck=lab[lab.clicked==1][["event_id","itemID"]].rename(columns={"itemID":"ci"})
c=ev.reset_index().merge(ck,on="event_id",how="left").merge(x,on=["user_id","timestamp"]); c=c[c.clicked==1].reset_index(drop=True)
R=c.merge(pd.read_csv("offers/c152.csv"),on="rowid",how="left"); ha=(R.itemID==R.ci).to_numpy(float)
uu,inv=np.unique(c.user_id,return_inverse=True); idx=np.random.default_rng(0).integers(0,len(uu),(400,len(uu)))
for t in sys.argv[1:]:
    P=c.merge(pd.read_csv(f"offers/{t}.csv"),on="rowid",how="left"); d=(P.itemID==P.ci).to_numpy(float)-ha
    g=d.mean()*100; se=(np.bincount(inv,weights=d,minlength=len(uu))[idx].sum(1)/len(d)*100).std()
    p=0.5*(1+erf(g/se/sqrt(2))) if se>0 else float('nan')
    print(f"{t:6s} dLB {g:+.3f} (SE {se:.3f}) z {g/se if se else 0:+.2f} P>0 {p:.3f} worst {g-2*se:+.3f}")
