"""H1: regime shift with user event index. Fit on 6-7 Jan, test clicked slates on 8 Jan.
Compare slate_acc of (a) smoothed CTR (b) choice share (c) co-click taste (d) blends, overall and by user event index."""
import pandas as pd, numpy as np, scipy.sparse as sp
rng = np.random.default_rng(0)
D = "C:/Users/arunn/Downloads/huawei)techarena/Huawei-TechArena-2026/data/round-1/phase-2-round-1-input/"
fb = pd.read_csv(D+"feedback_long.csv").sort_values(["timestamp","event_id"]).reset_index(drop=True)
fb["day"] = pd.to_datetime(fb.timestamp, unit="s").dt.day
ev = fb.groupby("event_id").agg(t=("timestamp","first"), c=("clicked","max"), u=("user_id","first"), day=("day","first")).sort_values("t")
ev["uidx"] = ev.groupby("u").cumcount()
fb = fb.merge(ev[["uidx"]], left_on="event_id", right_index=True)
items = pd.Index(fb.itemID.unique()); users = pd.Index(fb.user_id.unique())
fb["ii"] = items.get_indexer(fb.itemID); fb["ui"] = users.get_indexer(fb.user_id)
TEST_DAY = 8
fit = fb[fb.day < TEST_DAY]; test = fb[fb.day == TEST_DAY]
# repeat impressions to same user
seen = fit.groupby(["ui","ii"]).size()
test_pairs = pd.MultiIndex.from_arrays([test.ui, test.ii])
rep = test_pairs.isin(seen.index)
print("test impressions that are repeats to same user:", rep.mean().round(4), "ctr repeat", test.clicked[rep].mean().round(3), "ctr new-to-user", test.clicked[~rep].mean().round(3))
# (a) smoothed CTR
imp = np.bincount(fit.ii, minlength=len(items)).astype(float); clk = np.bincount(fit.ii, weights=fit.clicked, minlength=len(items))
prior = clk.sum()/imp.sum(); a = 20
sctr = (clk + a*prior)/(imp + a)
# (b) choice share among clicked slates
fc = fit[fit.event_id.isin(ev.index[ev.c == 1])]
imp2 = np.bincount(fc.ii, minlength=len(items)).astype(float); clk2 = np.bincount(fc.ii, weights=fc.clicked, minlength=len(items))
share = (clk2 + a/3)/(imp2 + a)
# (b2) CTR weighted by user index (late = more selective)
w = (fit.uidx.values + 1.0)
impw = np.bincount(fit.ii, weights=w, minlength=len(items)); clkw = np.bincount(fit.ii, weights=w*fit.clicked, minlength=len(items))
wctr = (clkw + a*prior*w.mean())/(impw + a*w.mean())
# (b3) CTR day 7 only
f7 = fit[fit.day == 7]
imp7 = np.bincount(f7.ii, minlength=len(items)).astype(float); clk7 = np.bincount(f7.ii, weights=f7.clicked, minlength=len(items))
ctr7 = (clk7 + a*clk7.sum()/imp7.sum())/(imp7 + a)
# (c) co-click taste: user click matrix on fit
fcl = fit[fit.clicked == 1]
U = sp.csr_matrix((np.ones(len(fcl)), (fcl.ui, fcl.ii)), shape=(len(users), len(items)))
U.data[:] = 1
pop = np.asarray(U.sum(0)).ravel() + 1e-9
C = (U.T @ U).tocsr().astype(float)           # item co-click counts
C.setdiag(0); C.eliminate_zeros()
dn = sp.diags(1/np.sqrt(pop))
Cn = dn @ C @ dn                                 # cosine-ish
S = (U @ Cn).tocsr()                             # user x item taste score
taste = np.asarray(S[test.ui.values, test.ii.values]).ravel()
test = test.assign(sctr=sctr[test.ii], share=share[test.ii], wctr=wctr[test.ii], ctr7=ctr7[test.ii], taste=taste)
tc = test[test.event_id.isin(ev.index[(ev.c == 1) & (ev.day == TEST_DAY)])].copy()
print("test clicked slates:", tc.event_id.nunique(), "users", tc.ui.nunique())
def slate_acc(df, col):
    s = df[col].values + rng.uniform(0, 1e-9, len(df))
    top = df.assign(s=s).groupby("event_id").s.transform("max") == s
    return df.clicked.values[top.values].mean() if top.any() else np.nan
def boot(df, col, base="sctr", B=300):
    ue = df.groupby("ui").event_id.unique()
    us = ue.index.values
    acc_e = df.assign(s=0.0)
    # per-event hit indicators
    def hits(col):
        s = df[col].values + rng.uniform(0, 1e-9, len(df))
        top = df.assign(s=s).groupby("event_id").s.transform("max") == s
        h = df[top.values].groupby("event_id").clicked.max()
        return h
    h1 = hits(col); h0 = hits(base)
    d = (h1 - h0).groupby(df.drop_duplicates("event_id").set_index("event_id").ui).sum()
    n = df.drop_duplicates("event_id").groupby("ui").size()
    diffs = []
    for _ in range(B):
        idx = rng.integers(0, len(d), len(d))
        diffs.append(d.values[idx].sum()/n.values[idx].sum())
    return h1.mean(), h1.mean()-h0.mean(), np.std(diffs)
tc["shuf"] = rng.permutation(tc.sctr.values)
for col in ["sctr","share","wctr","ctr7","taste","shuf"]:
    m, dlt, se = boot(tc, col)
    print(f"{col:6s} slate_acc {m:.4f}  diff vs sctr {dlt:+.4f} ± {se:.4f}")
# blends: rank-normalise within test, z-score
for lam in [0.25, 0.5, 1, 2, 4]:
    tc["bl"] = np.log(tc.sctr) + lam*tc.taste
    m, dlt, se = boot(tc, "bl")
    print(f"blend log(sctr)+{lam}*taste slate_acc {m:.4f} diff {dlt:+.4f} ± {se:.4f}")
# by user index bucket
tc["ub"] = pd.cut(tc.uidx, [-1, 9, 13, 16, 19], labels=["0-9","10-13","14-16","17-19"])
for b, g in tc.groupby("ub", observed=True):
    out = {col: round(slate_acc(g, col), 3) for col in ["sctr","share","taste"]}
    print("uidx", b, "slates", g.event_id.nunique(), out)
# taste coverage: fraction of test clicked slates where user has any fit clicks
has = tc.groupby("event_id").taste.max() > 0
print("clicked test slates with nonzero taste:", has.mean().round(3))
