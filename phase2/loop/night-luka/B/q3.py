# Q3: thin-history known users: missdecay pick (md) vs new-user consensus item (c1), exact on clicked rows.
import sys, hashlib, numpy as np, pandas as pd
r=int(sys.argv[1]); x=pd.read_pickle(f"rows_r{r}.pkl").drop_duplicates("rowid")
B="C:/Users/luka/Documents/Huawei/"; fb=pd.read_parquet(B+f"phase-2-round-{r}-input/feedback_long.parquet")
cc=fb[fb.clicked==1].groupby(["user_id","itemID"]).size()
x["h"]=x.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
WIN={1:1736380800,2:1736812800}; x["late"]=x.day>=2
k=x[~x.new&(x.clk==1)].copy()
k["mdc"]=[cc.get((u,i),0) if i is not None else 0 for u,i in zip(k.user_id,k.md)]
for c in ("md","c1"): k[f"hit_{c}"]=(k[c]==k.ci).astype(float); k[f"on_{c}"]=[(a in s) for a,s in zip(k[c],k.slate)]
def se(d,u):
    g=pd.Series(d).groupby(u.values).sum().values; rng=np.random.default_rng(0); idx=rng.integers(0,len(g),(300,len(g)))
    return (g[idx].sum(1)/len(d)*100).std()
def rep(name,m):
    s=k[m]
    if len(s)<20: print(f"  {name:30s} n {len(s)}"); return
    d=(s.hit_c1-s.hit_md).values; both=(s.on_md&s.on_c1).values; ch=(s.md!=s.c1).values
    print(f"  {name:30s} n {len(s):5d} users {s.user_id.nunique():4d} | md hit {100*s.hit_md.mean():5.1f} on {100*s.on_md.mean():5.1f} | c1 hit {100*s.hit_c1.mean():5.1f} on {100*s.on_c1.mean():5.1f}"
          f" | c1-md {100*d.mean():+6.2f} ({se(d,s.user_id):.2f}) pts-of-all {100*d.sum()/len(k):+.3f} | both-on {100*d[both].mean():+6.2f} n{both.sum()} | h0/h1 {100*d[s.h.values==0].mean():+.1f}/{100*d[s.h.values==1].mean():+.1f} early/late {100*d[~s.late.values].mean():+.1f}/{100*d[s.late.values].mean():+.1f}")
print(f"R{r} known clicked rows {len(k)}; with md {k.md.notna().sum()}")
w=k.md.notna()
print("by user's past clicks ncl (rows with a valid past click)")
for a,b in ((1,1),(2,2),(3,3),(1,3),(4,5),(6,10),(11,999)): rep(f"ncl {a}-{b}",w&(k.ncl>=a)&(k.ncl<=b))
print("by clicks on md item (mdc)")
for a,b in ((1,1),(2,2),(3,999)): rep(f"mdc {a}-{b}",w&(k.mdc>=a)&(k.mdc<=b))
print("thin x mdc=1")
rep("ncl1-3 & mdc=1",w&(k.ncl<=3)&(k.mdc==1)); rep("ncl1-3 & mdc>=2",w&(k.ncl<=3)&(k.mdc>=2))
rep("mdc=1 & md not in last-5d top50? (c1 differs)",w&(k.mdc==1)&(k.md!=k.c1))
print("by row index, thin (ncl<=3)")
for a,b in ((0,0),(1,4),(5,14)): rep(f"ncl<=3 k {a}-{b}",w&(k.ncl<=3)&(k.k>=a)&(k.k<=b))
print("[side, other loop's lane] known, no valid past click: lane-A pick not available here; c1 hit")
s=k[~w]; print(f"  n {len(s)} c1 hit {100*s.hit_c1.mean():.1f} on {100*s.on_c1.mean():.1f}")
