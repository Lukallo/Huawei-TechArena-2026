import pandas as pd, numpy as np, hashlib
D="C:/Users/luka/Documents/Huawei/"
for r in (1,2):
    inp=f"{D}phase-2-round-{r}-input/"
    fb=pd.read_parquet(inp+"feedback_long.parquet"); x=pd.read_parquet(inp+"x_pred.parquet"); cat=pd.read_parquet(inp+"catalog.parquet")
    lab=pd.read_csv(f"{D}phase-2-round-{r}-labels.csv")
    print(r, fb.shape, x.shape, cat.shape, lab.shape, fb.dtypes.to_dict())
    print(" fb t", fb.timestamp.min(), fb.timestamp.max(), "x t", x.timestamp.min(), x.timestamp.max(), "lab t", lab.timestamp.min(), lab.timestamp.max())
    lab=lab[lab.timestamp>=x.timestamp.min()]
    lab=lab.merge(x,on=["user_id","timestamp"])
    lab.to_parquet(f"lab{r}.parquet")
    print(" lab rows in round", len(lab), "events", lab.event_id.nunique(), "slate size", lab.groupby("event_id").size().describe().round(2).to_dict())
    print(" fb events", fb.event_id.nunique(), "users", fb.user_id.nunique(), "items", fb.itemID.nunique(), "slate", fb.groupby("event_id").size().mean(), "click rate/event", fb.groupby("event_id").clicked.max().mean())
    cat["life"]=(cat.valid_to-cat.valid_from)/86400
    print(" cat life days", cat.life.describe().round(2).to_dict())
    t0=x.timestamp.min(); t1=x.timestamp.max()
    print(" cat valid at start", ((cat.valid_from<=t0)&(cat.valid_to>t0)).sum(), "starting in round", ((cat.valid_from>t0)&(cat.valid_from<=t1)).sum(), "valid whole round", ((cat.valid_from<=t0)&(cat.valid_to>t1)).sum(), "seen in fb", cat.itemID.isin(fb.itemID).sum())
    seen=set(fb.user_id); x["new"]=~x.user_id.isin(seen); print(" new rows", x.new.sum(), "new users", x[x.new].user_id.nunique())
    ev=lab.groupby("rowid").agg(n=("itemID","size"),c=("clicked","max"))
    print(" click rate", ev.c.mean(), " new:", ev.c[ev.index.isin(x[x.new].rowid)].mean())
