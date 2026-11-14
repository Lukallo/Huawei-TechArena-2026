import pandas as pd, numpy as np
D = "C:/Users/arunn/Downloads/huawei)techarena/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/"
fb = pd.read_csv(D+"feedback_long.csv").sort_values(["timestamp","event_id"]).reset_index(drop=True)
cat = pd.read_csv(D+"catalog.csv")
day = lambda t: pd.to_datetime(t, unit="s")
fb["day"] = day(fb.timestamp).dt.day
fb["hour"] = day(fb.timestamp).dt.hour
fb["hbin"] = (fb.timestamp - fb.timestamp.min())//(6*3600)  # 6h bins over 3 days
ev = fb.groupby("event_id").agg(t=("timestamp","first"), c=("clicked","max"), u=("user_id","first")).sort_values("t")
ev["hbin"] = (ev.t - ev.t.min())//(6*3600)
print("click rate by 6h bin:", ev.groupby("hbin").c.mean().round(3).tolist())
# per-user event index
ev["uidx"] = ev.groupby("u").cumcount()
print("click rate by user event index:", ev.groupby("uidx").c.mean().round(3).tolist())
# both: within 6h bin, by user index tercile
ev["uq"] = pd.qcut(ev.uidx, 4, labels=False)
print(ev.pivot_table(index="hbin", columns="uq", values="c", aggfunc="mean").round(3))
# per-item cumulative exposures before this impression
fb["iexp"] = fb.groupby("itemID").cumcount()
fb["iexp_bin"] = pd.cut(fb.iexp, [-1,0,2,5,10,20,40,80,200], labels=False)
print("click rate by item prior exposure bin:", fb.groupby("iexp_bin").clicked.mean().round(3).to_dict(), fb.groupby("iexp_bin").size().to_dict())
# control for time: within 6h bin
print(fb.pivot_table(index="hbin", columns="iexp_bin", values="clicked", aggfunc="mean").round(3))
# per item: ctr by day for items shown on all 3 days; is the decline uniform (multiplicative) or item-specific?
g = fb.groupby(["itemID","day"]).agg(n=("clicked","size"), k=("clicked","sum")).unstack()
g = g.dropna()
ctr = g["k"]/g["n"]
print("items on all 3 days:", len(ctr))
print("mean ctr by day:", ctr.mean().round(4).to_dict())
print("corr ctr d6 vs d7:", np.corrcoef(ctr[6], ctr[7])[0,1].round(3), "d6 vs d8", np.corrcoef(ctr[6], ctr[8])[0,1].round(3), "d7 vs d8", np.corrcoef(ctr[7], ctr[8])[0,1].round(3))
# ratio: does an item's CTR decline relate to its exposures?
n6 = g["n"][6]; n67 = g["n"][6]+g["n"][7]
print("corr(n exposures d6-7, ctr8/ctr6)", np.corrcoef(n67, (ctr[8]+.01)/(ctr[6]+.01))[0,1].round(3))
print("corr(n exposures d6-7, ctr8)", np.corrcoef(n67, ctr[8])[0,1].round(3), "corr(n6, ctr6)", np.corrcoef(n6, ctr[6])[0,1].round(3))
# first-shown day effects
fs = fb.groupby("itemID").agg(first_t=("timestamp","min"))
fs["first_day"] = day(fs.first_t).dt.day
fb = fb.merge(fs[["first_day"]], left_on="itemID", right_index=True)
print(fb.pivot_table(index="day", columns="first_day", values="clicked", aggfunc=["mean","size"]).round(3))
# items shown on only 1 day: count by day and CTR
nd = fb.groupby("itemID").day.nunique()
fb["ndays"] = fb.itemID.map(nd)
print(fb.pivot_table(index="day", columns="ndays", values="clicked", aggfunc=["mean","size"]).round(3))
# per-item exposures per day: are items shown uniformly?
print("impressions per item per day quantiles", fb.groupby(["itemID","day"]).size().quantile([.1,.5,.9]).to_dict())
# catalogue: items expiring early -- were they shown? CTR?
early = cat[cat.valid_to < 1736812800]
print("early-expiring items", len(early), "shown", early.itemID.isin(fb.itemID).mean().round(3))
late = cat[cat.valid_from > 1736380800]
print("late-launch items", len(late), "shown", late.itemID.isin(fb.itemID).mean().round(3))
ictr = fb.groupby("itemID").clicked.agg(["mean","size"])
print("ctr of early-expiring shown items", ictr.loc[ictr.index.isin(early.itemID),"mean"].mean().round(4), "vs all", ictr["mean"].mean().round(4))
# items in fb not in catalog
notcat = set(fb.itemID) - set(cat.itemID)
print("shown-not-in-catalog items", len(notcat), "their impressions", fb.itemID.isin(notcat).sum(), "ctr", fb[fb.itemID.isin(notcat)].clicked.mean().round(3))
