"""alt_hits_cmd.py's derivation (9f94d04), applied to an existing offers CSV built with C152b (= --early 36). usage: derive_alt.py OFFERS.csv"""
import sys, json, pandas as pd
inp = "/home/user/ta/data/r2in"
p = pd.read_csv(sys.argv[1]).set_index("rowid").itemID
fb = pd.read_csv(f"{inp}/feedback_long.csv"); x = pd.read_csv(f"{inp}/x_pred.csv")
cat = pd.read_csv(f"{inp}/catalog.csv").set_index("itemID")
clk = fb[fb.clicked == 1][["user_id", "itemID"]].drop_duplicates()
m = x[x.user_id.isin(set(fb.user_id))].merge(clk, on="user_id", how="left")
m["v"] = [(it in cat.index) and (cat.at[it, "valid_from"] <= t < cat.at[it, "valid_to"]) if isinstance(it, str) else False
          for it, t in zip(m.itemID, m.timestamp)]
hv = m.groupby("rowid").v.any(); nv = x[x.rowid.isin(hv[~hv].index)]
vc = nv.rowid.map(p).value_counts(); top = vc.index[:2].tolist()
ok = len(top) == 2 and all(t in cat.index for t in top) and vc.iloc[:2].sum() >= 0.6 * len(nv)
print(f"rows {len(nv)}; top5:", vc.head(5).to_dict(), "| cover %.1f%%" % (100 * vc.iloc[:2].sum() / max(len(nv), 1)), "OK" if ok else "NOT OK")
print("ALT", json.dumps(top))
