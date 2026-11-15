"""Data-only alt_hits rule (no model run). Uses ONLY the round input dir (pre-round feedback + catalogue + x_pred times).
usage: python derive_hits_r4.py ROUND_INPUT_DIR [--variant base|v1|v2|v3|ctrl1|ctrl2|ctrl3] [--json]
Prints the alt_hits list in the exact config format: "alt_hits": ["itm_...", ...]  (plus a diagnostics table on stderr).
Rule (PREREG.md):
  item stats over ALL feedback in the input: fe_shows / fe_win = shows / click rate at a user's FIRST exposure to the item;
  last day = the 24 h before the last feedback event; ld_shows, pd_shows = shows on the last / previous day; ld_fe, ld_fe_win.
  valid = valid_from <= first x_pred time < valid_to.
  live = valid and ld_fe >= 100 (still being shown to new users on the last day; drops saturated items like 26ec/034d).
  HEAD (= #152's triggers, derived without the model): live, fe_shows >= 200; top 2 by fe_win; OK only if both fe_win >= 0.10.
  base = HEAD.  v1 = HEAD + up to 3 live items with fe_shows >= 200 and fe_win >= 0.05, by fe_win.
  v2 = HEAD + up to 3 live RISING items (ld_shows >= pd_shows) with ld_fe_win >= 0.03, by ld_fe_win.
  v3 = HEAD + up to 3 live blanket items (fe_shows >= 200, fe_win >= 0.04) by ld_shows (most shown on the last day).
  ctrlK = HEAD + for each tail item of vK a random live item (seed 0) with total shows within +-25 % (else nearest),
        not in any list; win rates not used.
"""
import sys, json, numpy as np, pandas as pd
a = sys.argv[1:]; inp = a[0]
var = a[a.index("--variant") + 1] if "--variant" in a else "v1"
fb = pd.read_csv(f"{inp}/feedback_long.csv"); x = pd.read_csv(f"{inp}/x_pred.csv")
cat = pd.read_csv(f"{inp}/catalog.csv").set_index("itemID")
t0 = x.timestamp.min()
fb = fb.sort_values(["timestamp", "event_id"], kind="mergesort")
fb["k"] = fb.groupby(["user_id", "itemID"]).cumcount() + 1
last = fb.timestamp.max(); nu = fb.user_id.nunique()
ld = fb[fb.timestamp >= last - 86400]; pdy = fb[(fb.timestamp < last - 86400) & (fb.timestamp >= last - 2 * 86400)]
g = fb.groupby("itemID").agg(shows=("clicked", "size"), users=("user_id", "nunique"))
g = g.join(fb[fb.k == 1].groupby("itemID").clicked.agg(fe_shows="size", fe_win="mean"))
g = g.join(ld.groupby("itemID").size().rename("ld_shows")).join(pdy.groupby("itemID").size().rename("pd_shows"))
g = g.join(ld[ld.k == 1].groupby("itemID").clicked.agg(ld_fe="size", ld_fe_win="mean")).fillna(0)
g["valid"] = [(i in cat.index) and cat.at[i, "valid_from"] <= t0 < cat.at[i, "valid_to"] for i in g.index]
g["share"] = g.users / nu
g["live"] = g.valid & (g.ld_fe >= 100)
pool = g[g.live & (g.fe_shows >= 200)].sort_values("fe_win", ascending=False)
head = pool.index[:2].tolist(); head_ok = len(head) == 2 and (pool.fe_win.iloc[:2] >= 0.10).all()
def tail(v):
    if v == "v1":
        c = g[g.live & (g.fe_shows >= 200) & (g.fe_win >= 0.05)].sort_values("fe_win", ascending=False)
    elif v == "v2":
        c = g[g.live & (g.ld_shows >= g.pd_shows) & (g.ld_fe_win >= 0.03)].sort_values("ld_fe_win", ascending=False)
    elif v == "v3":
        c = g[g.live & (g.fe_shows >= 200) & (g.fe_win >= 0.04)].sort_values("ld_shows", ascending=False)
    else:
        return []
    return [i for i in c.index if i not in head][:3]
T = {v: tail(v) for v in ("v1", "v2", "v3")}
if var == "base": out = head
elif var in T: out = head + T[var]
elif var.startswith("ctrl"):
    rng = np.random.default_rng(0); used = set(head) | {i for t in T.values() for i in t}; out = list(head)
    cand = g[g.live & ~g.index.isin(used)]
    for it in T["v" + var[-1]]:
        s = g.at[it, "shows"]; c = cand[(cand.shows >= 0.75 * s) & (cand.shows <= 1.25 * s) & ~cand.index.isin(out)]
        if len(c) == 0: c = cand[~cand.index.isin(out)].iloc[[int(np.argmin(np.abs(cand[~cand.index.isin(out)].shows - s)))]]
        out.append(c.index[int(rng.integers(len(c)))])
else: sys.exit("unknown variant")
cols = ["shows", "share", "fe_shows", "fe_win", "ld_shows", "pd_shows", "ld_fe", "ld_fe_win"]
print(f"variant {var}; feedback users {nu}; head ok: {head_ok}", file=sys.stderr)
print(g.loc[out, cols].round(3).to_string(), file=sys.stderr)
if not head_ok: print("NOT OK: fewer than 2 head items -> ship without alt_hits", file=sys.stderr)
if not head_ok:
    out = []                      # NOT OK: never print a usable list (round 3's input gave a 2-item list that must not ship)
print(json.dumps(out) if "--json" in a else '"alt_hits": ' + json.dumps(out))
