import pandas as pd, numpy as np, hashlib
D="C:/Users/luka/Documents/Huawei/"
for r in (1,2):
    inp=f"{D}phase-2-round-{r}-input/"
    fb=pd.read_parquet(inp+"feedback_long.parquet"); x=pd.read_parquet(inp+"x_pred.parquet"); cat=pd.read_parquet(inp+"catalog.parquet")
    lab=pd.read_parquet(f"lab{r}.parquet")
    seen=set(fb.user_id); x["new"]=~x.user_id.isin(seen)
    x=x.sort_values(["user_id","timestamp"]); x["k"]=x.groupby("user_id").cumcount()
    t0=x.timestamp.min()
    w=fb[(fb.timestamp>=t0-5*86400)&(fb.clicked==1)]
    pop=w.itemID.value_counts()
    rank={i:n for n,i in enumerate(pop.index)}
    print("round",r,"top5 counts",pop.head(8).tolist(), "total clicks",len(w))
    L=lab.merge(x[["rowid","new","k"]],on="rowid")
    L=L[L.new]
    L["rk"]=L.itemID.map(rank).fillna(9999).astype(int)
    ev=L.groupby("rowid").agg(k=("k","first"),c=("clicked","max"),n=("itemID","size"),has1=("rk",lambda s:(s==0).any()),minrk=("rk","min"))
    print(" new events",len(ev),"click",ev.c.mean().round(3),"slate n",ev.n.mean().round(2),"#1 on slate",ev.has1.mean().round(3))
    ck=L[L.clicked==1]
    print(" clicked rank dist:",(ck.rk.clip(upper=20).value_counts(normalize=True).sort_index().round(3)).to_dict())
    # hindsight: best fixed item overall and for first rows
    hs=ck.itemID.value_counts()
    print(" hindsight top items share of clicked rows:",[(rank.get(i,-1),round(c/len(ck),3)) for i,c in hs.head(8).items()])
    for lo,hi in ((0,0),(1,2),(3,5),(6,9),(10,14)):
        s=ck[(ck.k>=lo)&(ck.k<=hi)]; h=s.itemID.value_counts()
        print("  k",lo,hi,"n",len(s),[(rank.get(i,-1),round(c/len(s),3)) for i,c in h.head(5).items()])
    # impressions on slate by rank among new events, click rate given shown
    g=L.groupby("rk").agg(sh=("clicked","size"),cl=("clicked","sum")); g["ctr"]=g.cl/g.sh
    print(g.head(8).round(3).to_string())
    # user-level: number of distinct clicked items per new user
    u=ck.groupby("user_id").itemID.agg(["nunique","size"])
    print(" per new user distinct clicked", u["nunique"].describe().round(2).to_dict(), "clicks", u["size"].mean())
    top=ck.groupby("user_id").itemID.agg(lambda s:s.value_counts().iloc[0]).sum()/len(ck)
    print(" oracle per-user best single item share", round(top,3))
