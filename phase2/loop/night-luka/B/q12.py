# Q1/Q2: new users. hit rates of consensus #1..#3 by segment, exact on clicked rows; on-slate shares; best alternative per segment.
import sys, hashlib, numpy as np, pandas as pd
r=int(sys.argv[1]); x=pd.read_pickle(f"rows_r{r}.pkl").drop_duplicates("rowid")
x["h"]=x.user_id.map(lambda u:int(hashlib.md5(u.encode()).hexdigest(),16)%2)
n=x[x.new&(x.clk==1)].copy(); N=len(n); print(f"R{r} new-user clicked rows {N} (of {x.new.sum()} new rows; click rate {N/x.new.sum():.3f})")
for j in (1,2,3):
    c=n[f"c{j}"]; n[f"hit{j}"]=(c==n.ci).astype(float); n[f"on{j}"]=[ (a in s) for a,s in zip(c,n.slate)]
def se(d,u):
    g=pd.Series(d).groupby(u.values).sum().values; rng=np.random.default_rng(0); idx=rng.integers(0,len(g),(300,len(g)))
    return (g[idx].sum(1)/len(d)*100).std()
def rep(name,m):
    s=n[m]; 
    if len(s)<30: return
    d=s.hit2-s.hit1
    print(f"  {name:28s} n {len(s):5d} | #1 hit {100*s.hit1.mean():5.1f} on {100*s.on1.mean():5.1f} | #2 hit {100*s.hit2.mean():5.1f} on {100*s.on2.mean():5.1f} | #3 {100*s.hit3.mean():5.1f} | #2-#1 {100*d.mean():+6.2f} ({se(d.values,s.user_id):.2f}) | both-on #2-#1 {100*d[s.on1&s.on2].mean():+6.2f} n{int((s.on1&s.on2).sum())}"
          f" | top clicked {s.ci.value_counts().index[0][-8:]} {100*s.ci.value_counts().iloc[0]/len(s):.1f}")
print("ALL"); rep("all",n.index==n.index)
print("by row index k"); [rep(f"k={a}-{b}",(n.k>=a)&(n.k<=b)) for a,b in ((0,0),(1,1),(2,2),(3,4),(5,8),(9,14))]
print("by day of row"); [rep(f"day {d}",n.day==d) for d in range(5)]
print("by first-row day"); [rep(f"fday {d}",n.fday==d) for d in range(5)]
print("by first-row hour"); [rep(f"fhour {a}-{b}",(n.fhour>=a)&(n.fhour<=b)) for a,b in ((0,5),(6,11),(12,17),(18,23))]
print("by row hour"); [rep(f"hour {a}-{b}",(n.hour>=a)&(n.hour<=b)) for a,b in ((0,5),(6,11),(12,17),(18,23))]
print("by span (days first->last row)"); [rep(f"span {a}-{b}",(n.span>=a)&(n.span<b)) for a,b in ((0,1),(1,2),(2,3),(3,4),(4,5))]
cq=n.groupby("user_id").c1.transform("nunique"); print("by #1 changes within user (expiry)"); rep("c1 constant",cq==1); rep("c1 changes",cq>1)
for it in n.c1.unique(): rep(f"c1={it[-8:]}",n.c1==it)
print("halves"); [rep(f"half {h}",n.h==h) for h in (0,1)]
# best-in-hindsight item per row-day among valid items: clicked share
print("most-clicked items for new users, by day (share of clicked rows; c1 share)")
for d in range(5):
    s=n[n.day==d]; vc=s.ci.value_counts()
    print(f"  day {d} n {len(s)}: "+", ".join(f"{i[-8:]} {100*v/len(s):.1f}" for i,v in vc.head(4).items())+f" | c1 {100*s.hit1.mean():.1f}")
