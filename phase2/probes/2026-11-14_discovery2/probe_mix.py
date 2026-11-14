"""H3: click-population mix shift. Late-index clicks come from persistent heavy clickers; do they choose differently?
Also: sign check of sqrt(idx) weighting on the second split (fit 6 -> test 7)."""
import pandas as pd, numpy as np, scipy.sparse as sp
rng = np.random.default_rng(3)
D = "C:/Users/arunn/Downloads/huawei)techarena/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/"
fb = pd.read_csv(D+"feedback_long.csv").sort_values(["timestamp","event_id"]).reset_index(drop=True)
fb["day"] = pd.to_datetime(fb.timestamp, unit="s").dt.day
ev = fb.groupby("event_id").agg(t=("timestamp","first"), c=("clicked","max"), day=("day","first"), u=("user_id","first")).sort_values("t")
ev["uidx"] = ev.groupby("u").cumcount(); ev["uclk_before"] = ev.groupby("u").c.cumsum() - ev.c
fb = fb.merge(ev[["uidx","uclk_before"]], left_on="event_id", right_index=True)
items = pd.Index(fb.itemID.unique()); fb["ii"] = items.get_indexer(fb.itemID)
users = pd.Index(fb.user_id.unique()); fb["ui"] = users.get_indexer(fb.user_id); NI = len(items)
def ctr_from(df, a=20, w=None):
    w = np.ones(len(df)) if w is None else w
    imp = np.bincount(df.ii, weights=w, minlength=NI); clk = np.bincount(df.ii, weights=w*df.clicked, minlength=NI)
    p = clk.sum()/max(imp.sum(), 1); return (clk + a*p*w.mean())/(imp + a*w.mean())
def hits(df, score):
    d = df.assign(s=score + rng.uniform(0, 1e-9, len(df)))
    top = d.groupby("event_id").s.transform("max") == d.s
    return d[top].groupby("event_id").clicked.max()
def paired(df, h1, h0, B=300):
    uu = df.drop_duplicates("event_id").set_index("event_id").ui.loc[h1.index].values
    d = (h1 - h0).groupby(uu).sum(); n = h1.groupby(uu).size()
    bs = [d.values[i].sum()/n.values[i].sum() for i in (rng.integers(0, len(d), len(d)) for _ in range(B))]
    return h1.mean(), h1.mean()-h0.mean(), np.std(bs)
# --- click share by user prior-click bucket, by day; extrapolation of the x_pred click population ---
ev["pb"] = pd.cut(ev.uclk_before, [-1,0,2,4,7,40], labels=["0","1-2","3-4","5-7","8+"])
print("share of CLICKS by prior-click bucket, per day:\n", ev[ev.c == 1].groupby(["day","pb"], observed=True).size().unstack().apply(lambda r: (r/r.sum()).round(3), axis=1))
print("click rate per day by bucket:\n", ev.pivot_table(index="day", columns="pb", values="c", aggfunc="mean", observed=True).round(3))
# user-level persistence: clicks on day 6-7 vs day 8 click count
uc = ev.pivot_table(index="u", columns="day", values="c", aggfunc="sum").fillna(0)
print("corr(user clicks d6+d7, clicks d8):", np.corrcoef(uc[6]+uc[7], uc[8])[0,1].round(3), "  corr(d6,d8)", np.corrcoef(uc[6], uc[8])[0,1].round(3), " corr(d7,d8)", np.corrcoef(uc[7], uc[8])[0,1].round(3))
# --- slate_acc by prior-click bucket on day 8 ---
f = fb[fb.day < 8]; t8 = fb[(fb.day == 8) & fb.event_id.isin(ev.index[ev.c == 1])].copy()
s0 = ctr_from(f); s1 = ctr_from(f, w=np.sqrt(f.uidx.values+1.0))
t8["pb"] = pd.cut(t8.uclk_before, [-1,0,2,4,7,40], labels=["0","1-2","3-4","5-7","8+"])
# co-click taste (fit)
fcl = f[f.clicked == 1]
U = sp.csr_matrix((np.ones(len(fcl)), (fcl.ui, fcl.ii)), shape=(len(users), NI)); U.data[:] = 1
pop = np.asarray(U.sum(0)).ravel() + 1e-9; C = (U.T @ U).tocsr().astype(float); C.setdiag(0); C.eliminate_zeros()
dn = sp.diags(1/np.sqrt(pop)); S = (U @ (dn @ C @ dn)).tocsr()
t8["taste"] = np.asarray(S[t8.ui.values, t8.ii.values]).ravel()
for b, g in t8.groupby("pb", observed=True):
    h0 = hits(g, s0[g.ii.values]); h1 = hits(g, s1[g.ii.values]); ht = hits(g, g.taste.values)
    hb = hits(g, np.log(s0[g.ii.values]) + 1.0*g.taste.values)
    print(f"prior clicks {b:4s}: slates {g.event_id.nunique():5d}  sctr {h0.mean():.3f}  sqrt-idx ctr {h1.mean():.3f}  taste {ht.mean():.3f}  blend {hb.mean():.3f}  taste nonzero {(g.groupby('event_id').taste.max()>0).mean():.2f}")
# --- sign check on second split: fit 6 -> test 7 ---
f6 = fb[fb.day == 6]; t7 = fb[(fb.day == 7) & fb.event_id.isin(ev.index[ev.c == 1])]
h0 = hits(t7, ctr_from(f6)[t7.ii.values])
for name, w in [("sqrt(idx+1)", np.sqrt(f6.uidx.values+1.0)), ("idx+1", f6.uidx.values+1.0), ("drop idx<3", (f6.uidx.values >= 3).astype(float))]:
    h1 = hits(t7, ctr_from(f6, w=w)[t7.ii.values]); m, d, se = paired(t7, h1, h0)
    print(f"fit6->7 {name:12s}: slate_acc {m:.4f} diff {d:+.4f} ± {se:.4f}")
# and on the brief's split: fit first 80% by time, test last 20%
cut = fb.timestamp.quantile(0.8); ff = fb[fb.timestamp < cut]; tt = fb[(fb.timestamp >= cut) & fb.event_id.isin(ev.index[ev.c == 1])]
h0 = hits(tt, ctr_from(ff)[tt.ii.values])
for name, w in [("sqrt(idx+1)", np.sqrt(ff.uidx.values+1.0)), ("drop idx<3", (ff.uidx.values >= 3).astype(float)), ("sqrt & drop<3", np.sqrt(ff.uidx.values+1.0)*(ff.uidx.values >= 3))]:
    h1 = hits(tt, ctr_from(ff, w=w)[tt.ii.values]); m, d, se = paired(tt, h1, h0)
    print(f"fit80%->last20% {name:12s}: slate_acc {m:.4f} (base {h0.mean():.4f}) diff {d:+.4f} ± {se:.4f}  slates {len(h1)}")
hs = hits(tt, rng.permutation(ctr_from(ff)[tt.ii.values])); print("shuffled control slate_acc", round(hs.mean(), 4))
