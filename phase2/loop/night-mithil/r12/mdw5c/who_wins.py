"""MDW5 vs MDW5C (COLD_SKIP_SHOWN 0) on the round-4 input: the users the switch changes, and what they click in the round-3 game."""
import pandas as pd, numpy as np
I = "/home/user/ta/data/r4in"
x = pd.read_csv(f"{I}/x_pred.csv", dtype={"rowid": str, "user_id": str}).set_index("rowid")
x["a"] = pd.read_csv("/home/user/ta/r4check/MDW5.csv", dtype=str).set_index("rowid").itemID
x["c"] = pd.read_csv("/home/user/ta/mdw5c/MDW5C.csv", dtype=str).set_index("rowid").itemID
d = x[x.a != x.c]; U = set(d.user_id)
print(f"rows that differ {len(d):,}, users {len(U):,}; MDW5C picks {d.c.value_counts().head(2).to_dict()}; MDW5 picks {d.a.value_counts().head(3).to_dict()}")
fb = pd.read_parquet(f"{I}/feedback_long.parquet"); fb[["user_id", "itemID", "event_id"]] = fb[["user_id", "itemID", "event_id"]].astype(str)
cat = pd.read_parquet(f"{I}/catalog.parquet").astype({"itemID": str}); valid4 = set(cat.itemID)
g = fb[(fb.timestamp >= 1736380800) & fb.user_id.isin(U)]                       # their round-3 game slates
ev = g.groupby("event_id").agg(u=("user_id", "first"), t=("timestamp", "first"))
win = g[g.clicked == 1].drop_duplicates("event_id").set_index("event_id").itemID; ev["win"] = win
cl = ev[ev.win.notna()]
print(f"their game slates {len(ev):,}, clicked {len(cl):,} ({len(cl)/len(ev):.1%}) by {cl.u.nunique()} users")
w = cl.win.value_counts()
print("what they click (top 8): item | clicks | share | clicking users | in round-4 catalogue")
for i, n in w.head(8).items():
    print(f"  {i[:14]} {n:5,} {n/len(cl):6.1%} {cl[cl.win == i].u.nunique():4} {'yes' if i in valid4 else 'NO (expired)'}")
v = cl[cl.win.isin(valid4)]
print(f"clicks on items still valid in round 4: {len(v):,} ({len(v)/len(cl):.1%}) by {v.u.nunique()} users")
vw = v.win.value_counts()
print("  of those, top items:", [(i[:14], int(n), v[v.win == i].u.nunique()) for i, n in vw.head(5).items()])
for item in ("itm_4b2af1506a714d7f6cb5c197fc4f0d27", "itm_7c65a119d2a19e465a20aff47788f8e9"):
    on = set(g[g.itemID == item].event_id); e = ev[ev.index.isin(on)]; c2 = e[e.win.notna()]
    print(f"  {item[:14]}: on {len(e):,} of their slates, clicked slates {len(c2):,}, won {int((c2.win == item).sum())}")
# late round-3 behaviour (last 2 game days): what do they click once 860db2b0 is gone?
late = cl[cl.t >= 1736380800 + 3 * 86400]
print(f"last 2 game days: clicked slates {len(late):,}; top winners {[(i[:14], int(n)) for i, n in late.win.value_counts().head(4).items()]}")
