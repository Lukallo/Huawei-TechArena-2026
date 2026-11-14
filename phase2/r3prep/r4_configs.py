"""Write the between-rounds candidate configs (JSON for sweep.py) from a round's input + our submitted settings.
  python r4_configs.py ROUND_INPUT REF_PRED.csv OUT_configs.json ['<submitted settings json>']
REF_PRED = our offers on that input under the submitted config (e.g. p_<ref>.csv from a first sweep, or the
reproduced submission). alt_hits candidates = the 2 items we most often gave to known users with no valid past click,
in BOTH orders (order matters: round 2's +0.15 came from one order only)."""
import sys, json, pandas as pd
inp, refp, out = sys.argv[1:4]
ref = json.loads(sys.argv[4]) if len(sys.argv) > 4 else {"reoffer_recent": 2, "tie_decay": 0, "warm_rule": "missdecay", "new_user_item": "prev_round"}
fb = pd.read_csv(f"{inp}/feedback_long.csv"); x = pd.read_csv(f"{inp}/x_pred.csv")
cat = pd.read_csv(f"{inp}/catalog.csv").set_index("itemID")
p = pd.read_csv(refp).set_index("rowid").itemID
clk = fb[fb.clicked == 1][["user_id", "itemID"]].drop_duplicates()
m = x[x.user_id.isin(set(fb.user_id))].merge(clk, on="user_id", how="left")
m["v"] = [(it in cat.index) and (cat.at[it, "valid_from"] <= t < cat.at[it, "valid_to"]) if isinstance(it, str) else False
          for it, t in zip(m.itemID, m.timestamp)]
hv = m.groupby("rowid").v.any(); nv = x[x.rowid.isin(hv[~hv].index)]
top = nv.rowid.map(p).value_counts().index[:2].tolist()
print("known no-valid-click rows", len(nv), "top picks there", top)
B = {k: v for k, v in ref.items() if k not in ("warm_rule", "warm_m", "warm_d", "warm_a", "warm_b", "alt_hits")}
c = {"ref": ref}
for mm, dd in ((0.1, 0.1), (0.1, 0.2), (0.2, 0.1), (0.2, 0.2), (0.05, 0.2), (0.3, 0.1)):
    c[f"miss_m{mm}_d{dd}"] = dict(B, warm_rule="missdecay", warm_m=mm, warm_d=dd)
for b in (4, 6, 8, 12):
    c[f"k{b}"] = dict(B, warm_rule="ratio", warm_a=0.0, warm_b=float(b))
c["mode2_only_warm"] = dict(B)
c["no_new_user_rule"] = {k: v for k, v in ref.items() if k != "new_user_item"}
if len(top) == 2:
    c["altA"] = dict(ref, alt_hits=[top[0], top[1]]); c["altB"] = dict(ref, alt_hits=[top[1], top[0]])
json.dump(c, open(out, "w"), indent=0); print(len(c), "configs ->", out)
