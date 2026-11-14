"""H2: horizon decay of item appeal. Lag-1 vs lag-2 predictability with matched information; shrinkage sweep.
Also: launch effect of items first shown on the test day."""
import pandas as pd, numpy as np
rng = np.random.default_rng(1)
D = "C:/Users/arunn/Downloads/huawei)techarena/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/"
fb = pd.read_csv(D+"feedback_long.csv").sort_values(["timestamp","event_id"]).reset_index(drop=True)
fb["day"] = pd.to_datetime(fb.timestamp, unit="s").dt.day
xp = pd.read_csv(D+"x_pred.csv"); xp["day"] = pd.to_datetime(xp.timestamp, unit="s").dt.day
print("x_pred rows per user per day:", xp.groupby(["user_id","day"]).size().value_counts().sort_index().to_dict())
ev = fb.groupby("event_id").agg(c=("clicked","max"), day=("day","first"), u=("user_id","first"))
items = pd.Index(fb.itemID.unique()); fb["ii"] = items.get_indexer(fb.itemID)
fb["ui"] = pd.Index(fb.user_id.unique()).get_indexer(fb.user_id)
NI = len(items)
def ctr_from(df, a=20):
    imp = np.bincount(df.ii, minlength=NI).astype(float); clk = np.bincount(df.ii, weights=df.clicked, minlength=NI)
    p = clk.sum()/imp.sum(); return (clk + a*p)/(imp + a), imp, clk
# --- reliability and lag correlations (items with >=5 impressions in each day) ---
half = rng.random(len(fb)) < 0.5
daily = {}
for d in [6,7,8]:
    f = fb[fb.day == d]
    daily[d] = ctr_from(f, a=0)
    h1 = ctr_from(f[half[f.index]], a=0); h2 = ctr_from(f[~half[f.index]], a=0)
    m = (h1[1] >= 5) & (h2[1] >= 5)
    print(f"day {d}: split-half corr of raw CTR (n>=5 each half): {np.corrcoef(h1[0][m], h2[0][m])[0,1]:.3f}  items {m.sum()}")
for d1, d2 in [(6,7),(7,8),(6,8)]:
    m = (daily[d1][1] >= 5) & (daily[d2][1] >= 5)
    print(f"corr CTR day{d1} vs day{d2}: {np.corrcoef(daily[d1][0][m], daily[d2][0][m])[0,1]:.3f}")
# --- slate_acc by fit set -> test day ---
def slate_acc_boot(test_df, score, B=300):
    df = test_df.assign(s=score + rng.uniform(0, 1e-9, len(test_df)))
    top = df.groupby("event_id").s.transform("max") == df.s
    h = df[top].groupby("event_id").clicked.max()
    uu = df.drop_duplicates("event_id").set_index("event_id").ui.loc[h.index]
    hs = h.groupby(uu.values).sum(); ns = h.groupby(uu.values).size()
    bs = [hs.values[i].sum()/ns.values[i].sum() for i in (rng.integers(0, len(hs), len(hs)) for _ in range(B))]
    return h.mean(), np.std(bs), h
def test_set(d):
    t = fb[(fb.day == d) & fb.event_id.isin(ev.index[ev.c == 1])]
    return t
res = {}
for name, fitmask, td in [("fit6->7", fb.day == 6, 7), ("fit6->8", fb.day == 6, 8), ("fit7->8", fb.day == 7, 8),
                          ("fit67->8", fb.day < 8, 8), ("fit6half->8", (fb.day == 6) & half, 8), ("fit6half->7", (fb.day == 6) & half, 7)]:
    s, imp, clk = ctr_from(fb[fitmask]); t = test_set(td)
    m, se, h = slate_acc_boot(t, s[t.ii.values]); res[name] = h
    print(f"{name:12s} clicks in fit {int(clk.sum()):6d}  slate_acc {m:.4f} ± {se:.4f}")
# paired: fit6half->8 vs fit7->8 (lag 2 vs lag 1, matched information)
d = (res["fit6half->8"] - res["fit7->8"]); print("lag2 - lag1 (matched clicks), paired diff:", round(d.mean(), 4), "± %.4f" % (d.std()/np.sqrt(len(d))))
# --- shrinkage sweep on fit67->8 and fit6->8 ---
for fitname, fitmask in [("fit67->8", fb.day < 8), ("fit6->8", fb.day == 6)]:
    t = test_set(8)
    for a in [0, 5, 20, 50, 100, 300, 1000]:
        s, _, _ = ctr_from(fb[fitmask], a=a)
        m, se, _ = slate_acc_boot(t, s[t.ii.values], B=50)
        print(f"{fitname} a={a:5d} slate_acc {m:.4f}")
# --- launch effect: first-time items on day 8 (never shown day 6-7) ---
s67, imp67, _ = ctr_from(fb[fb.day < 8])
t = test_set(8).copy(); t["new"] = imp67[t.ii.values] == 0; t["s"] = s67[t.ii.values]
g = t.groupby("event_id").agg(has_new=("new","any"))
tn = t[t.event_id.isin(g.index[g.has_new])]
print("day-8 clicked slates with a never-shown item:", tn.event_id.nunique())
print("  P(chosen | new item in clicked slate):", tn[tn.new].clicked.mean().round(3), "n new items", tn.new.sum())
top = tn.groupby("event_id").s.transform("max") == tn.s
print("  P(chosen | top-CTR item in those slates):", tn[top].clicked.mean().round(3))
# same for day 7 (never shown day 6)
s6, imp6, _ = ctr_from(fb[fb.day == 6]); t7 = test_set(7).copy(); t7["new"] = imp6[t7.ii.values] == 0; t7["s"] = s6[t7.ii.values]
g7 = t7.groupby("event_id").new.any(); tn7 = t7[t7.event_id.isin(g7.index[g7])]
top7 = tn7.groupby("event_id").s.transform("max") == tn7.s
print("day-7 clicked slates with never-shown item:", tn7.event_id.nunique(), "P(chosen|new)", tn7[tn7.new].clicked.mean().round(3), "n", tn7.new.sum(), "P(chosen|topCTR)", tn7[top7].clicked.mean().round(3))
# unconditional CTR of new items on day 8 vs old, and vs top-decile CTR items
f8 = fb[fb.day == 8]; new8 = imp67[f8.ii.values] == 0
print("day8 CTR new items", f8.clicked[new8].mean().round(4), "n", new8.sum(), " old items", f8.clicked[~new8].mean().round(4))
q = np.quantile(s67[imp67 > 0], 0.9); hi = s67[f8.ii.values] >= q
print("day8 CTR of items in top decile of fit67 smoothed CTR:", f8.clicked[hi & ~new8].mean().round(4), "n", (hi & ~new8).sum())
