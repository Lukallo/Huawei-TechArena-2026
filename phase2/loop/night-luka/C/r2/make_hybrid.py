"""make_hybrid.py ROUND_INPUT EARLY.csv LATE.csv HOURS OUT.csv : rows with t < min(x_pred t) + HOURS*3600 take EARLY's pick, else LATE's."""
import sys, pandas as pd
inp, e, l, h, out = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
x = pd.read_csv(f"{inp}/x_pred.csv", dtype={"rowid": str}); T0 = x.timestamp.min()
E = pd.read_csv(e, dtype=str).set_index("rowid").itemID; L = pd.read_csv(l, dtype=str).set_index("rowid").itemID
early = (x.timestamp < T0 + h * 3600).to_numpy()
o = pd.DataFrame({"rowid": x.rowid, "itemID": [E[r] if f else L[r] for r, f in zip(x.rowid, early)]})
o.to_csv(out, index=False); print(out, "early rows", int(early.sum()), "changed vs LATE", int((o.itemID.to_numpy() != L.reindex(x.rowid).to_numpy()).sum()))
