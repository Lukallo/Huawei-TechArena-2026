"""Secondary (PREREG amendment 1): picker (fixed tau) vs a rule's picks on each pair's test cut, same h2h."""
import sys, os, json, pandas as pd, picker as P, picker2 as Q
root, pre, days, tau, rule = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), sys.argv[5]
ds = list(map(int, days.split(",")))
for a, b in zip(ds[:-1], ds[1:]):
    tr, te = Q.load(root, pre, a, True), Q.load(root, pre, b, False); m = Q.fit(tr)
    te = te.assign(p=m.predict(te[Q.FEATS]))
    pb = te[te.is_base == 1].drop_duplicates("rowid").set_index("rowid").p
    best = te.sort_values(["rowid", "p"], ascending=[True, False]).drop_duplicates("rowid").set_index("rowid")
    over = (best.p - best.index.map(pb).astype(float)) > tau
    pick = best.base.where(~over, best.itemID)                               # the picker's full output
    r = pd.read_csv(os.path.join(Q.path(root, pre, b), f"{rule}.csv"), dtype=str).set_index("rowid").itemID
    te2 = te.copy(); te2["base"] = te2.rowid.map(r)                          # h2h(base := rule, alt := picker)
    out = P.h2h(te2, pick)
    agree = (pick.reindex(r.index) == r).mean()
    print(f"  {pre} pair {a}->{b} picker vs {rule}: agree {agree:.2%}  " + json.dumps({k: round(v, 4) for k, v in out.items()}), flush=True)
