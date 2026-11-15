"""check.py REF.csv F1.csv ...: rows/dup/invalid per file, picks changed vs REF, and on clicked changed rows wins/losses (labels)."""
import sys, numpy as np, pandas as pd
from math import erf, sqrt
I="/home/user/ta/data/r2in"; L="/home/user/ta/data/r2lab/phase-2-round-2-labels.csv"
x=pd.read_csv(f"{I}/x_pred.csv"); cat=pd.read_csv(f"{I}/catalog.csv"); cv=dict(zip(cat.itemID,zip(cat.valid_from,cat.valid_to)))
lab=pd.read_csv(L); ev=lab.groupby("event_id").agg(user_id=("user_id","first"),timestamp=("timestamp","first"),clicked=("clicked","max"))
ck=lab[lab.clicked==1][["event_id","itemID"]].rename(columns={"itemID":"ci"})
ev=ev.reset_index().merge(ck,on="event_id",how="left").merge(x,on=["user_id","timestamp"]); c=ev[ev.clicked==1]
R=pd.read_csv(sys.argv[1]).rename(columns={"itemID":"a"})
for f in sys.argv[1:]:
    p=pd.read_csv(f); m=x.merge(p,on="rowid",how="left")
    inv=sum(1 for it,t in zip(m.itemID,m.timestamp) if it not in cv or not (cv[it][0]<=t<=cv[it][1]))
    j=R.merge(p,on="rowid"); ch=set(j.rowid[j.a!=j.itemID]); cc=c[c.rowid.isin(ch)].merge(R,on="rowid").merge(p,on="rowid")
    w=int((cc.itemID==cc.ci).sum()); l=int((cc.a==cc.ci).sum())
    print(f"{f.split('/')[-1]:12s} rows {len(p)} dup {len(p)-p.rowid.nunique()} invalid {inv} | changed {len(ch)} clicked-changed {len(cc)} new-wins {w} old-wins {l}")
