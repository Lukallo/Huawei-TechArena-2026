import pandas as pd, numpy as np
ev = pd.read_pickle("ev2.pkl"); fb = pd.read_parquet("r2in/feedback_long.parquet"); cat = pd.read_csv("r2in/catalog.csv").set_index("itemID")
R0=1736812800; R1=1736380800
hits = ["itm_034de95054a99da3614748f30778e6cd","itm_80aaf0d0c7b07f6e4f37baa26c3e94ad","itm_7ad0c193ba7c002a8af2147ae346987b","itm_ec1704e050af0e1a5138d716efb34042","itm_26ec3536f5917e5e62dce7312387e0d5","itm_c3cccd873a08aaa66149ec12de77d82a","itm_7403b322f86b2f200b19832c34a6caf9"]
ev["day"]=(ev.timestamp-R0)//86400
ex = ev.explode("slate")
ex["win"]=(ex.slate==ex.ci)&(ex.clicked==1)
for h in hits:
    f = fb[fb.itemID==h]; fr=f[f.timestamp>=R1]; fp=f[f.timestamp<R1]
    e = ex[ex.slate==h]
    print(h[-6:], "valid", (cat.at[h,"valid_from"]-R0)/86400, (cat.at[h,"valid_to"]-R0)/86400, "| pre shows/clk", len(fp), int(fp.clicked.sum()), "| r1 shows/clk", len(fr), int(fr.clicked.sum()), "users", fr[fr.clicked==1].user_id.nunique(),
          "| r2 shows", len(e), "clk", int(e.win.sum()))
    print("    by seg:", e.groupby("seg").agg(sh=("win","size"), w=("win","sum")).to_dict("index"))
    print("    by day shows/clk:", {int(d):(len(g), int(g.win.sum())) for d,g in e.groupby("day")})
# r1: when do hits get shown? r1 shows per day for 034de & 26ec
for h in hits[:1]+hits[4:5]:
    f = fb[(fb.itemID==h)&(fb.timestamp>=R1)]
    print(h[-6:], "r1 by day", {int(d):(len(g), int(g.clicked.sum())) for d,g in f.groupby((f.timestamp-R1)//86400)})
# new users: clicked item share by day
c = ev[(ev.clicked==1)&(ev.seg=="new")]
print(pd.crosstab(c.day, c.ci.str[-6:]))
c = ev[(ev.seg=="new")]
print("new users slates day0 sample:", c[c.day==0].slate.map(lambda s: tuple(sorted(x[-6:] for x in s))).value_counts().head(6).to_dict())
print("new users slates day4:", c[c.day==4].slate.map(lambda s: tuple(sorted(x[-6:] for x in s))).value_counts().head(6).to_dict())
# items first valid in r2 window count; any offered?
new_items = cat[(cat.valid_from>=R0)].index
print("items valid_from>=R0:", len(new_items), "offered in r2:", ex[ex.slate.isin(set(new_items))].slate.nunique(), "rows", ex.slate.isin(set(new_items)).sum(), "wins", ex[ex.slate.isin(set(new_items))].win.sum())
ni = cat[(cat.valid_from>R0)].index
print("items valid_from>R0:", len(ni), "offered:", ex[ex.slate.isin(set(ni))].slate.nunique(), ex.slate.isin(set(ni)).sum(), ex[ex.slate.isin(set(ni))].win.sum())
print(ex[ex.slate.isin(set(new_items))].groupby("slate").agg(sh=("win","size"), w=("win","sum")).sort_values("sh").tail(8))
