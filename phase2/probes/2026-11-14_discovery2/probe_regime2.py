"""Mechanism: is day-6 low information because of the DAY or because of the USER'S EVENT INDEX?
Fit CTR on impression subsets by user index bucket (matched clicks), test slate_acc on day 8.
Also: popularity variants (raw clicks vs index-weighted), index-weight sweep, item x hour-of-day interaction."""
import pandas as pd, numpy as np
rng = np.random.default_rng(2)
D = "C:/Users/arunn/Downloads/huawei)techarena/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/"
fb = pd.read_csv(D+"feedback_long.csv").sort_values(["timestamp","event_id"]).reset_index(drop=True)
fb["day"] = pd.to_datetime(fb.timestamp, unit="s").dt.day
fb["hour"] = pd.to_datetime(fb.timestamp, unit="s").dt.hour
ev = fb.groupby("event_id").agg(t=("timestamp","first"), c=("clicked","max"), day=("day","first"), u=("user_id","first")).sort_values("t")
ev["uidx"] = ev.groupby("u").cumcount()
ev["uclk_before"] = ev.groupby("u").c.cumsum() - ev.c
fb = fb.merge(ev[["uidx","uclk_before"]], left_on="event_id", right_index=True)
items = pd.Index(fb.itemID.unique()); fb["ii"] = items.get_indexer(fb.itemID)
fb["ui"] = pd.Index(fb.user_id.unique()).get_indexer(fb.user_id); NI = len(items)
print("click rate by prior clicks (first 12):", ev.groupby("uclk_before").c.mean().round(3).head(12).tolist())
print(ev.pivot_table(index=pd.cut(ev.uidx,[-1,4,9,14,19]), columns=pd.cut(ev.uclk_before,[-1,0,1,2,4,8,20]), values="c", aggfunc="mean", observed=True).round(3))
def ctr_from(df, a=20, w=None):
    w = np.ones(len(df)) if w is None else w
    imp = np.bincount(df.ii, weights=w, minlength=NI); clk = np.bincount(df.ii, weights=w*df.clicked, minlength=NI)
    p = clk.sum()/max(imp.sum(), 1); return (clk + a*p*w.mean())/(imp + a*w.mean()), imp, clk
def slate_acc_boot(test_df, score, B=200):
    df = test_df.assign(s=score + rng.uniform(0, 1e-9, len(test_df)))
    top = df.groupby("event_id").s.transform("max") == df.s
    h = df[top].groupby("event_id").clicked.max()
    uu = df.drop_duplicates("event_id").set_index("event_id").ui.loc[h.index]
    hs = h.groupby(uu.values).sum(); ns = h.groupby(uu.values).size()
    bs = [hs.values[i].sum()/ns.values[i].sum() for i in (rng.integers(0, len(hs), len(hs)) for _ in range(B))]
    return h.mean(), np.std(bs), h
t8 = fb[(fb.day == 8) & fb.event_id.isin(ev.index[ev.c == 1])]
print("\n-- fit on user-index buckets (days 6-7), test day 8; clicks in fit shown --")
for lo, hi in [(0,2),(3,5),(6,8),(9,11),(12,13),(0,6),(7,13)]:
    f = fb[(fb.day < 8) & (fb.uidx >= lo) & (fb.uidx <= hi)]
    s, imp, clk = ctr_from(f); m, se, _ = slate_acc_boot(t8, s[t8.ii.values])
    print(f"uidx {lo:2d}-{hi:2d}: clicks {int(clk.sum()):6d} impressions {int(imp.sum()):6d} slate_acc {m:.4f} ± {se:.4f}")
# matched clicks: subsample day-7 impressions to 3000 clicks vs uidx 0-2 subsample to 3000 clicks
print("\n-- matched: random subsets with ~3000 clicks --")
for name, mask in [("uidx0-2", (fb.day < 8) & (fb.uidx <= 2)), ("uidx3-6", (fb.day < 8) & (fb.uidx >= 3) & (fb.uidx <= 6)), ("day7", fb.day == 7), ("uidx11-13", (fb.day < 8) & (fb.uidx >= 11))]:
    f = fb[mask]; accs = []
    for r in range(5):
        frac = 3000/f.clicked.sum(); sub = f[rng.random(len(f)) < frac]
        s, imp, clk = ctr_from(sub); m, _, _ = slate_acc_boot(t8, s[t8.ii.values], B=1); accs.append(m)
    print(f"{name:10s} slate_acc mean of 5 subsamples {np.mean(accs):.4f} (sd {np.std(accs):.4f})")
# day-6 only, split by index within day 6
print("\n-- within day 6 only, by index --")
for lo, hi in [(0,2),(3,4),(5,9)]:
    f = fb[(fb.day == 6) & (fb.uidx >= lo) & (fb.uidx <= hi)]
    s, imp, clk = ctr_from(f); m, se, _ = slate_acc_boot(t8, s[t8.ii.values])
    print(f"day6 uidx {lo}-{hi}: clicks {int(clk.sum()):6d} slate_acc {m:.4f} ± {se:.4f}")
# weight sweep: w = (uidx+1)^p, and drop uidx<k
print("\n-- index weighting on fit 6-7 -> 8 (paired vs unweighted a=20) --")
f = fb[fb.day < 8]; s0, _, _ = ctr_from(f); m0, _, h0 = slate_acc_boot(t8, s0[t8.ii.values])
uu = t8.drop_duplicates("event_id").set_index("event_id").ui
def paired(h1):
    d = (h1 - h0).groupby(uu.loc[h1.index].values).sum(); n = h1.groupby(uu.loc[h1.index].values).size()
    bs = [d.values[i].sum()/n.values[i].sum() for i in (rng.integers(0, len(d), len(d)) for _ in range(300))]
    return (h1.mean()-h0.mean()), np.std(bs)
for p in [0.5, 1, 2, 3]:
    s, _, _ = ctr_from(f, w=(f.uidx.values+1.0)**p); m, _, h = slate_acc_boot(t8, s[t8.ii.values]); d, se = paired(h)
    print(f"w=(idx+1)^{p}: slate_acc {m:.4f} diff {d:+.4f} ± {se:.4f}")
for k in [3, 5, 7, 10]:
    g = f[f.uidx >= k]; s, _, _ = ctr_from(g); m, _, h = slate_acc_boot(t8, s[t8.ii.values]); d, se = paired(h)
    print(f"drop uidx<{k}: slate_acc {m:.4f} diff {d:+.4f} ± {se:.4f}")
# weight by prior clicks? (selectivity may be about satiation)
for name, w in [("1/(1+uclk_before)", 1/(1+f.uclk_before.values)), ("uclk_before+1", f.uclk_before.values+1.0)]:
    s, _, _ = ctr_from(f, w=w); m, _, h = slate_acc_boot(t8, s[t8.ii.values]); d, se = paired(h)
    print(f"w={name}: slate_acc {m:.4f} diff {d:+.4f} ± {se:.4f}")
# popularity variants (raw click counts) -> slate_acc day 8
print("\n-- popularity (click counts) variants, fit 6-7 -> 8 --")
for name, w, mask in [("raw clicks 6-7", None, f.day < 8), ("clicks day 7", None, f.day == 7), ("idx-weighted clicks", (f.uidx.values+1.0), f.day < 8), ("idx^2-weighted", (f.uidx.values+1.0)**2, f.day < 8)]:
    g = f[mask]; ww = None if w is None else w[mask.values]
    _, _, clk = ctr_from(g, w=ww); m, _, h = slate_acc_boot(t8, clk[t8.ii.values]); d, se = paired(h)
    print(f"{name:20s} slate_acc {m:.4f} diff vs sctr {d:+.4f} ± {se:.4f}")
# item x hour-of-day interaction: residual correlation day7 vs day8
print("\n-- item x hour-of-day interaction --")
fb["hb"] = fb.hour // 6
def resid(d):
    g = fb[fb.day == d].groupby(["ii","hb"]).clicked.agg(["mean","size"])
    g = g[g["size"] >= 3]
    im = fb[fb.day == d].groupby("ii").clicked.mean(); hm = fb[fb.day == d].groupby("hb").clicked.mean()
    g["r"] = g["mean"] - im.reindex(g.index.get_level_values(0)).values - hm.reindex(g.index.get_level_values(1)).values
    return g["r"]
r7, r8 = resid(7), resid(8); j = pd.concat([r7, r8], axis=1, join="inner").dropna()
print("item x 6h-bin residual corr day7 vs day8:", np.corrcoef(j.iloc[:,0], j.iloc[:,1])[0,1].round(4), "n cells", len(j))
r6 = resid(6); j2 = pd.concat([r6, r7], axis=1, join="inner").dropna()
print("item x 6h-bin residual corr day6 vs day7:", np.corrcoef(j2.iloc[:,0], j2.iloc[:,1])[0,1].round(4), "n cells", len(j2))
