# usage: hyb.py INPUT LABELS anchor.csv sas.csv top.pkl OUTPREFIX
import sys, pickle, numpy as np, pandas as pd
inp, labf, anf, saf, topf, pre = sys.argv[1:7]
x = pd.read_csv(f"{inp}/x_pred.csv", dtype={"rowid": str})
cat = pd.read_csv(f"{inp}/catalog.csv").set_index("itemID")
fl = pd.read_csv(f"{inp}/feedback_long.csv"); clk = fl[fl.clicked == 1]
g = clk.groupby(["user_id", "itemID"]).timestamp.agg(["size", "max"]).reset_index()
uc = {u: list(zip(d.itemID, d["size"], d["max"])) for u, d in g.groupby("user_id")}
an = pd.read_csv(anf).set_index("rowid").itemID; sa = pd.read_csv(saf).set_index("rowid").itemID
top = pickle.load(open(topf, "rb"))
vf, vt = cat.valid_from.to_dict(), cat.valid_to.to_dict()
h1, h2, h3, flag = [], [], [], []
for r in x.itertuples(index=False):
    cl = uc.get(r.user_id, [])
    val = [(it, n, m) for it, n, m in cl if it in vf and vf[it] <= r.timestamp < vt[it]]
    s, a = sa[r.rowid], an[r.rowid]
    h1.append(a if val else s); h2.append(s if cl else a)
    t = top.get(r.rowid); pick = s
    if val and t is not None:
        tl = list(t); cand = [it for it, _, _ in val if it in tl]
        if cand: pick = max(cand, key=lambda it: (dict((i, (n, m)) for i, n, m in val)[it]))  # most-clicked, tie recent
    h3.append(pick); flag.append(bool(val))
x["flag"] = flag
for nm, v in [("h1_anchorvalid_else_sas", h1), ("h2_sas_newuser_anchor", h2), ("h3_sas_top50_pastclick", h3)]:
    pd.DataFrame({"rowid": x.rowid, "itemID": v}).to_csv(f"{pre}_{nm}.csv", index=False)
print("rows with valid past click:", np.mean(flag), " users with any click:", x.user_id.isin(uc).mean())
