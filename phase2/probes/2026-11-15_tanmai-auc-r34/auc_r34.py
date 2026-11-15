"""Within-slate AUC and slate_acc of our scorers on pooled game slates, rounds 3 and 4 only.
python auc_r34.py r4 R4_INPUT_DIR            train = round-4 feedback days 0-5, test = game days 6-7 (all round-4 data)
python auc_r34.py r3 R3_INPUT_DIR LABELS.parquet   train = round-3 input (3 logging days), test = the round-3 GAME labels
Scorers: uniform, popularity, CTR, past-click flag, last-click flag, history score (missdecay-style), LightGBM on all features.
Leak-safe: LightGBM trains on slates of period B with features from period A; test slates get features from A+B.
AUC per slate = P(score of clicked item > score of a non-clicked item on the same slate), ties 0.5; mean over slates.
SE = user bootstrap (200 Poisson draws)."""
import sys, time, numpy as np, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
T0 = time.time(); MODE, D = sys.argv[1], sys.argv[2]; DAY = 86400
log = lambda *a: print(f"[{time.time()-T0:5.0f}s]", *a, flush=True)

def load(path, cols=("event_id", "user_id", "timestamp", "itemID", "clicked")):
    f = pd.read_parquet(path, columns=list(cols)); return f

fb = load(f"{D}/feedback_long.parquet")
if MODE == "r4":
    t0 = fb.timestamp.min(); G0 = t0 + 3 * DAY
    A = fb[fb.timestamp < G0 + 1 * DAY]; B = fb[(fb.timestamp >= G0 + 1 * DAY) & (fb.timestamp < G0 + 3 * DAY)]
    TEST = fb[fb.timestamp >= G0 + 3 * DAY]; desc = "round-4 feedback: A = days 0-3, B = game days 1-2, TEST = game days 3-4"
else:
    t0 = fb.timestamp.min()
    A = fb[fb.timestamp < t0 + 2 * DAY]; B = fb[fb.timestamp >= t0 + 2 * DAY]
    TEST = load(sys.argv[3]); desc = "round-3: A = logging days 0-1, B = logging day 2, TEST = the round-3 GAME labels"
del fb
# integer codes for users, items, events (shared across all parts)
U = pd.Index(pd.concat([A.user_id, B.user_id, TEST.user_id]).unique()); I = pd.Index(pd.concat([A.itemID, B.itemID, TEST.itemID]).unique())
def code(f):
    return pd.DataFrame({"u": U.get_indexer(f.user_id).astype(np.int32), "i": I.get_indexer(f.itemID).astype(np.int32),
                         "t": f.timestamp.values.astype(np.int64), "c": f.clicked.values.astype(np.int8),
                         "e": pd.factorize(f.event_id)[0].astype(np.int32)})
A, B, TEST = code(A), code(B), code(TEST)
log(desc, "| rows A", len(A), "B", len(B), "TEST", len(TEST))

def slates(f):
    """keep slates with exactly one click and >= 2 distinct items"""
    g = f.groupby("e").agg(n=("i", "nunique"), c=("c", "sum"))
    keep = g.index[(g.c == 1) & (g.n >= 2)]
    return f[f.e.isin(keep)].drop_duplicates(["e", "i"]).copy()

def feats(base, S):
    """features for slate rows S from history base (strictly earlier)"""
    tmax = base.t.max(); g = base.c.mean()
    it = base.groupby("i").agg(shows=("c", "size"), clicks=("c", "sum"))
    rec = base[base.t >= tmax - 2 * DAY].groupby("i").c.sum()
    S = S.join(it, on="i"); S[["shows", "clicks"]] = S[["shows", "clicks"]].fillna(0)
    S["ctr"] = (S.clicks + 20 * g) / (S.shows + 20); S["pop"] = S.clicks; S["pop_recent"] = S.i.map(rec).fillna(0)
    ui = base.groupby(["u", "i"]).agg(ui_clicks=("c", "sum"), ui_shows=("c", "size"), ui_last_show=("t", "max"))
    lc = base[base.c == 1].groupby(["u", "i"]).t.max().rename("ui_last_click")
    ui = ui.join(lc); S = S.join(ui, on=["u", "i"])
    for k in ("ui_clicks", "ui_shows"): S[k] = S[k].fillna(0)
    # unclicked shows after the last click (the missdecay term)
    b2 = base.join(lc, on=["u", "i"]); after = b2[(b2.c == 0) & (b2.t > b2.ui_last_click.fillna(-1))].groupby(["u", "i"]).size().rename("ui_miss")
    S = S.join(after, on=["u", "i"]); S["ui_miss"] = S.ui_miss.fillna(0)
    S["h_since_click"] = np.where(S.ui_last_click.notna(), (S.t - S.ui_last_click) / 3600, 9999)
    S["h_since_show"] = np.where(S.ui_last_show.notna(), (S.t - S.ui_last_show) / 3600, 9999)
    last = base[base.c == 1].sort_values("t").groupby("u").i.last()
    S["is_last_click"] = (S.i.values == S.u.map(last).fillna(-2).values).astype(np.int8)
    S["u_clicks"] = S.u.map(base[base.c == 1].groupby("u").size()).fillna(0)
    S["size"] = S.groupby("e").i.transform("size")
    S["past"] = (S.ui_clicks > 0).astype(np.int8)
    return S

FEATS = ["ctr", "pop", "pop_recent", "ui_clicks", "ui_shows", "ui_miss", "h_since_click", "h_since_show", "is_last_click", "u_clicks", "size", "past"]
Sb = feats(A, slates(B)); St = feats(pd.concat([A, B]), slates(TEST))
log("train slates", Sb.e.nunique(), "rows", len(Sb), "| test slates", St.e.nunique(), "rows", len(St),
    f"| test: share of slates with a past-clicked item {St.groupby('e').past.max().mean():.3f}, clicked item was a past click {St[St.c==1].past.mean():.3f}")

rng = np.random.default_rng(0)
scores = {"uniform": rng.random(len(St)), "popularity": St["pop"].values + 1e-6 * rng.random(len(St)),
          "ctr": St.ctr.values, "past-click flag (else ctr)": St.past.values * 10 + St.ctr.values,
          "last-click flag (else ctr)": St.is_last_click.values * 10 + St.ctr.values,
          "history score (MD-style)": np.where(St.past.values == 1, 10 + St.ui_clicks.values - 0.1 * St.ui_miss.values - 0.1 * St.h_since_click.values / 24, St.ctr.values)}
try:
    import lightgbm as lgb
    hu = (Sb.u.values % 5 == 0)   # user-held-out validation fifth
    P = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=50, feature_fraction=0.9, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4)
    dtr = lgb.Dataset(Sb.loc[~hu, FEATS], Sb.c[~hu]); dva = lgb.Dataset(Sb.loc[hu, FEATS], Sb.c[hu])
    m = lgb.train(P, dtr, 600, valid_sets=[dva], callbacks=[lgb.early_stopping(40, verbose=False)])
    scores["LightGBM (all features)"] = m.predict(St[FEATS], num_iteration=m.best_iteration)
    imp = pd.Series(m.feature_importance("gain"), FEATS).sort_values(ascending=False); imp = (imp / imp.sum()).round(3)
    log(f"LightGBM best iteration {m.best_iteration}; gain share: {imp.head(6).to_dict()}")
except Exception as ex:
    log("LightGBM skipped:", repr(ex))

# ---- metrics
e = St.e.values; c = St.c.values; u_of_e = St.groupby("e").u.first(); order = np.argsort(e, kind="stable")
e, c = e[order], c[order]; bounds = np.flatnonzero(np.r_[True, e[1:] != e[:-1], True]); ne = len(bounds) - 1
uu, uinv = np.unique(u_of_e.loc[e[bounds[:-1]]].values, return_inverse=True); BW = rng.poisson(1.0, (200, len(uu)))
def per_slate(s):
    s = s[order]; auc = np.empty(ne); acc = np.empty(ne)
    for k in range(ne):
        a, b = bounds[k], bounds[k + 1]; ss = s[a:b]; cc = c[a:b]; sp = ss[cc == 1][0]; neg = ss[cc == 0]
        auc[k] = ((neg < sp).sum() + 0.5 * (neg == sp).sum()) / len(neg)
        mx = ss.max(); acc[k] = (sp == mx) / (ss == mx).sum()
    return auc, acc
def mse(v):
    s = np.bincount(uinv, v, len(uu)); n = np.bincount(uinv, minlength=len(uu)).astype(float)
    return v.mean(), ((BW @ s) / (BW @ n)).std()
R = {k: per_slate(v) for k, v in scores.items()}
print(f"\n== {MODE}: {desc}\ntest slates {ne:,} (one click, >=2 items), users {len(uu):,}\n| scorer | within-slate AUC | slate_acc | d AUC vs ctr | d acc vs ctr |\n|---|---|---|---|---|")
for k, (auc, acc) in R.items():
    da = mse(auc - R["ctr"][0]); dc = mse(acc - R["ctr"][1])
    print(f"| {k} | {mse(auc)[0]:.4f} ± {mse(auc)[1]:.4f} | {mse(acc)[0]:.4f} ± {mse(acc)[1]:.4f} | {da[0]:+.4f} ± {da[1]:.4f} | {dc[0]:+.4f} ± {dc[1]:.4f} |")
warm = St.groupby("e").past.max().loc[e[bounds[:-1]]].values == 1
print(f"\nby segment (AUC): warm slates (a past-clicked item on the slate) n={warm.sum():,}, cold n={(~warm).sum():,}")
for k, (auc, acc) in R.items():
    print(f"  {k:<28} warm {auc[warm].mean():.4f} / acc {acc[warm].mean():.4f} | cold {auc[~warm].mean():.4f} / acc {acc[~warm].mean():.4f}")
log("done")
