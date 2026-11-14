import pandas as pd, numpy as np, sys
D = "C:/Users/arunn/Downloads/huawei)techarena/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/"
fb = pd.read_csv(D+"feedback_long.csv")
xp = pd.read_csv(D+"x_pred.csv")
cat = pd.read_csv(D+"catalog.csv")
day = lambda t: pd.to_datetime(t, unit="s")
print("fb time range", day(fb.timestamp.min()), day(fb.timestamp.max()))
print("xp time range", day(xp.timestamp.min()), day(xp.timestamp.max()))
print("cat valid_from range", day(cat.valid_from.min()), day(cat.valid_from.max()))
print("cat valid_to range", day(cat.valid_to.min()), day(cat.valid_to.max()))
cat["dur_h"] = (cat.valid_to-cat.valid_from)/3600
print("duration hours quantiles", cat.dur_h.quantile([0,.1,.25,.5,.75,.9,1]).round(1).to_dict())
print("valid_from unique days:", day(cat.valid_from).dt.floor("D").value_counts().sort_index().to_dict())
print("valid_to unique days:", day(cat.valid_to).dt.floor("D").value_counts().sort_index().to_dict())
# Are valid_from mostly at window start?
print("frac valid_from == window start", (cat.valid_from==1736380800).mean())
print("frac valid_to == window end", (cat.valid_to==1736812800).mean())
# items shown in feedback vs catalog
shown = set(fb.itemID)
print("shown items", len(shown), "catalog", len(cat), "shown & cat", len(shown & set(cat.itemID)), "shown not in cat", len(shown-set(cat.itemID)))
# feedback days
fb["day"] = day(fb.timestamp).dt.floor("D")
print(fb.groupby("day").agg(n=("event_id","nunique"), clicks=("clicked","sum")))
xp["day"] = day(xp.timestamp).dt.floor("D")
print(xp.groupby("day").size())
# hour distribution
fb["hour"] = day(fb.timestamp).dt.hour
xp["hour"] = day(xp.timestamp).dt.hour
print("fb hour dist", fb.drop_duplicates("event_id").hour.value_counts(normalize=True).sort_index().round(3).to_dict())
print("xp hour dist", xp.hour.value_counts(normalize=True).sort_index().round(3).to_dict())
# click rate by hour
ev = fb.groupby("event_id").agg(t=("timestamp","first"), c=("clicked","max"), u=("user_id","first"))
ev["hour"] = day(ev.t).dt.hour
print("click rate by hour", ev.groupby("hour").c.mean().round(3).to_dict())
ev["day"] = day(ev.t).dt.floor("D")
print("click rate by day", ev.groupby("day").c.mean().round(4).to_dict())
# per-item: first shown time, number of shows per day
fs = fb.groupby("itemID").agg(first=("timestamp","min"), last=("timestamp","max"), n=("event_id","size"), clicks=("clicked","sum"))
fs["span_h"] = (fs["last"]-fs["first"])/3600
print("item impression count quantiles", fs.n.quantile([.1,.25,.5,.75,.9,.99,1]).to_dict())
print("item span hours quantiles", fs.span_h.quantile([.1,.25,.5,.75,.9,1]).round(1).to_dict())
# item appears on how many days
fs2 = fb.groupby("itemID").day.nunique()
print("item ndays dist", fs2.value_counts().to_dict())
# per user timestamps vs x_pred
ut = fb.groupby("user_id").timestamp.agg(["min","max"])
xu = xp.groupby("user_id").timestamp.agg(["min","max","size"])
print("xp rows per user", xu["size"].value_counts().head().to_dict())
j = xu.join(ut, rsuffix="_fb", how="left")
print("users in xp with fb", j["min_fb"].notna().mean())
print("gap xp.min - fb.max hours quantiles", ((j["min"]-j["max_fb"])/3600).quantile([.1,.5,.9]).round(1).to_dict())
# per-user feedback time span
print("user fb span hours quantiles", ((ut["max"]-ut["min"])/3600).quantile([.1,.5,.9]).round(1).to_dict())
# are user's 20 events spread across the 3 days?
ud = fb.drop_duplicates("event_id").groupby("user_id").day.nunique()
print("user ndays", ud.value_counts().to_dict())
# per-user time of day consistency: std hours
uh = fb.drop_duplicates("event_id").groupby("user_id").hour.std()
print("user hour std quantiles", uh.quantile([.1,.5,.9]).round(2).to_dict())
# catalog items in x_pred window that were shown in fb
cat["shown"] = cat.itemID.isin(shown)
print("catalog shown frac", cat.shown.mean())
print(cat.groupby(day(cat.valid_from).dt.floor("D")).shown.agg(["mean","size"]))
# slate composition: items per slate
print("slate sizes", fb.groupby("event_id").size().value_counts().to_dict())
# user-level: is the slate in fb showing same item multiple times to a user?
