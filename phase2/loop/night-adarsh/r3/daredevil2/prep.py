import pandas as pd, numpy as np, hashlib, pickle
lab = pd.read_csv("r2lab.csv")
x = pd.read_csv("r2in/x_pred.csv")
print(x.columns.tolist(), lab.timestamp.min(), lab.timestamp.max(), x.timestamp.min(), x.timestamp.max())
lab = lab[(lab.timestamp>=x.timestamp.min())&(lab.timestamp<=x.timestamp.max())]
ev = lab.groupby("event_id").agg(user_id=("user_id","first"), timestamp=("timestamp","first"), clicked=("clicked","max"), n=("itemID","size"), slate=("itemID", list))
ck = lab[lab.clicked==1][["event_id","itemID"]].rename(columns={"itemID":"ci"})
ev = ev.reset_index().merge(ck, on="event_id", how="left")
print(len(ev), ev.event_id.nunique())
ev = ev.merge(x, on=["user_id","timestamp"], how="inner").drop_duplicates("rowid").drop_duplicates("event_id")
print(len(ev))
for nm,f in (("ad","C:/ta/data/r2ours/r2_ours_submitted_model_r2ad.csv"),("p151","p_151.csv")):
    ev = ev.merge(pd.read_csv(f).rename(columns={"itemID":nm}), on="rowid", how="left")
ev["half"] = ev.user_id.map(lambda u: int(hashlib.md5(u.encode()).hexdigest(),16)%2)
ev = ev.sort_values(["user_id","timestamp"]).reset_index(drop=True)
ev["k"] = ev.groupby("user_id").cumcount()
ev.to_pickle("ev.pkl")
print(ev.clicked.mean(), ev.n.mean(), (ev.ad==ev.ci)[ev.clicked==1].mean(), (ev.p151==ev.ci)[ev.clicked==1].mean())
print("ad on slate", np.mean([a in s for a,s in zip(ev.ad, ev.slate)]), "p151 on slate", np.mean([a in s for a,s in zip(ev.p151, ev.slate)]))
c = ev[ev.clicked==1]
# user-equal weighting
for nm in ("ad","p151"):
    h = (c[nm]==c.ci)
    print(nm, "row", h.mean()*100, "user-mean", h.groupby(c.user_id).mean().mean()*100)
print(ev.n.value_counts().sort_index().to_dict())
print(c.groupby("n").apply(lambda d: pd.Series({"cnt":len(d),"ad":(d.ad==d.ci).mean(),"p151":(d.p151==d.ci).mean()})))
print(ev.groupby("n").clicked.mean())
