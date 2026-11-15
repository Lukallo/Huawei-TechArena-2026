import pandas as pd, numpy as np, collections
ev = pd.read_pickle("ev.pkl")
fb = pd.read_parquet("r2in/feedback_long.parquet")
print(fb.columns.tolist(), len(fb), fb.timestamp.min(), fb.timestamp.max())
cat = pd.read_csv("r2in/catalog.csv")
print(cat.columns.tolist())
vf = dict(zip(cat.itemID, cat.valid_from)); vt = dict(zip(cat.itemID, cat.valid_to))
R0 = 1736812800
# history per user: clicks count, shows count
cl = fb[fb.clicked==1].groupby(["user_id","itemID"]).size()
sh = fb.groupby(["user_id","itemID"]).size()
ucl = collections.defaultdict(dict); ush = collections.defaultdict(dict)
for (u,i),v in cl.items(): ucl[u][i]=v
for (u,i),v in sh.items(): ush[u][i]=v
known = set(fb.user_id)
rows=[]
for r in ev.itertuples():
    u=r.user_id; t=r.timestamp
    pc = {i:c for i,c in ucl.get(u,{}).items() if vf.get(i,1e18)<=t<vt.get(i,0)}
    seg = "new" if u not in known else ("warm" if pc else "novalid")
    if r.clicked==1:
        ci=r.ci
        if ci in ucl.get(u,{}): typ="pastclick"
        elif ci in ush.get(u,{}): typ="shown_nc"
        else: typ="neverseen"
    else: typ="noclick"
    n_pc_on = sum(1 for i in r.slate if i in pc)
    rows.append((seg,typ,len(pc),n_pc_on, r.p151 in r.slate))
ev[["seg","typ","npc","npc_on","p_on"]] = rows
ev.to_pickle("ev2.pkl")
c = ev[ev.clicked==1]
print(ev.groupby("seg").agg(rows=("clicked","size"), click=("clicked","mean"), n=("n","mean")))
print(pd.crosstab(c.seg, c.typ, normalize="index").round(3))
c = c.assign(hit=(c.p151==c.ci))
print(c.groupby("seg").hit.agg(["mean","size"]))
print("miss types, warm:"); m = c[(c.seg=="warm")&~c.hit]; print(m.typ.value_counts(normalize=True).round(3)); print("p151 on slate among misses", m.p_on.mean())
print("top clicked items among warm misses neverseen:", m[m.typ=="neverseen"].ci.value_counts().head(8).to_dict())
print("top clicked overall:", c.ci.value_counts().head(8).to_dict())
print("new users clicked:", c[c.seg=="new"].ci.value_counts().head(8).to_dict())
print("new users slate size", ev[ev.seg=="new"].n.value_counts().sort_index().to_dict())
print("new hit by k", c[c.seg=="new"].groupby("k").hit.mean().round(2).to_dict())
print("warm hit by k", c[c.seg=="warm"].groupby("k").hit.mean().round(3).to_dict())
day = (c.timestamp-R0)//86400
print("warm hit by day", c[c.seg=="warm"].groupby(day).hit.mean().round(3).to_dict())
print("new hit by day", c[c.seg=="new"].groupby(day).hit.mean().round(3).to_dict())
print("warm by n", c[c.seg=="warm"].groupby("n").hit.agg(["mean","size"]).round(3))
