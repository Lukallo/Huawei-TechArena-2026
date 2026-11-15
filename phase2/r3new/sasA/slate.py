# on-slate share and win-rate-when-on-slate, among x_pred rows that have a click in labels
import sys, pandas as pd
inp, labf, preds = sys.argv[1], sys.argv[2], sys.argv[3:]
x = pd.read_csv(f"{inp}/x_pred.csv", dtype={"rowid": str}); lab = pd.read_csv(labf)
lab = lab.merge(x, on=["user_id", "timestamp"])
ck = lab[lab.clicked == 1].groupby("rowid").itemID.apply(set); sl = lab.groupby("rowid").itemID.apply(set)
rows = ck.index
for p in preds:
    pr = pd.read_csv(p).set_index("rowid").itemID.reindex(rows)
    on = [pr[r] in sl[r] for r in rows]; win = [pr[r] in ck[r] for r in rows]
    n_on = sum(on); n_w = sum(win)
    print(f"{p.split('/')[-1]:45s} realised {n_w/len(rows)*100:6.2f}  on-slate {n_on/len(rows)*100:6.2f}  win|on {n_w/max(n_on,1)*100:6.2f}  (n={len(rows)})")
