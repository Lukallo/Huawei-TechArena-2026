import pandas as pd, numpy as np, sys
B="C:/Users/luka/Documents/Huawei/"
for r in (1,2):
    inp=f"{B}phase-2-round-{r}-input/"
    h=pd.read_parquet(inp+"feedback_long.parquet"); x=pd.read_csv(inp+"x_pred.csv"); cat=pd.read_csv(inp+"catalog.csv")
    lab=pd.read_csv(f"{B}phase-2-round-{r}-labels.csv")
    print(r,h.shape,h.dtypes.to_dict(),lab.shape)
    print("hist t",h.timestamp.min(),h.timestamp.max(),"x t",x.timestamp.min(),x.timestamp.max(),"lab t",lab.timestamp.min(),lab.timestamp.max())
    lr=lab[lab.timestamp>=x.timestamp.min()]
    m=lr.merge(x,on=["user_id","timestamp"])
    print("round label rows",len(lr),"matched",len(m),"events",m.event_id.nunique(),"rowids",m.rowid.nunique())
    m.to_parquet(f"lab{r}.parquet")
    ev=m.groupby("rowid").agg(n=("itemID","size"),c=("clicked","sum"))
    print(ev.n.value_counts().sort_index().to_dict(), "click rate",ev.c.mean())
    he=h.groupby("event_id").agg(n=("itemID","size"),c=("clicked","sum"))
    print("hist slate sizes",he.n.value_counts().sort_index().to_dict(),"click",he.c.mean(), "users",h.user_id.nunique(),"x users in hist",x.user_id.isin(h.user_id).groupby(x.user_id).first().mean())
    print("catalog",len(cat),(cat.valid_to-cat.valid_from).describe()[["min","50%","max"]].to_dict())
    print(open(inp+"round_config.json").read()[:1500])
