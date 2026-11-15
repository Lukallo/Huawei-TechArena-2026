"""Lever probe. usage: levers.py r2|r3
r2: hist = round-2 input feedback, rows = round-2 x_pred, slates = round-2 labels joined on (user,timestamp).
r3: hist = round-3 feedback days 0-1, rows/slates = day-2 events.
Per row computes base (r3c: most recent valid past click, else most-clicked item not shown) and lever alternatives,
then evaluates uncond win/row and CTR-when-shown with user bootstrap, halves, sign-flip control."""
import sys, hashlib, numpy as np, pandas as pd
mode = sys.argv[1]
H = "C:/Users/reddy/OneDrive/Desktop/Huawei/"
if mode == "r2":
    D = H + "work/disc12/shared/venue_data/round-2/phase-2-round-2-input/"
    fb = pd.read_parquet(D + "feedback_long.parquet", columns=["event_id", "user_id", "timestamp", "itemID", "clicked"])
    x = pd.read_parquet(D + "x_pred.parquet"); x["rowid"] = x.rowid.astype(str)
    L = pd.read_csv(H + "work/disc12/shared/venue_data/round-2/phase-2-round-2-labels.csv.gz")
    ev = L[["event_id", "user_id", "timestamp"]].drop_duplicates("event_id").merge(x, on=["user_id", "timestamp"])
    ev = ev.drop_duplicates("rowid").drop_duplicates("event_id")
    S = L.merge(ev[["event_id", "rowid"]], on="event_id")[["rowid", "itemID", "clicked"]]
    cat = pd.read_parquet(D + "catalog.parquet")
else:
    D = H + "phase-2-round-3-input/"
    full = pd.read_parquet(D + "feedback_long.parquet", columns=["event_id", "user_id", "timestamp", "itemID", "clicked"])
    t0 = full.timestamp.min(); T2 = t0 + 2 * 86400
    fb = full[full.timestamp < T2]
    te = full[full.timestamp >= T2]
    x = te[["event_id", "user_id", "timestamp"]].drop_duplicates("event_id").rename(columns={"event_id": "rowid"})
    S = te.rename(columns={"event_id": "rowid"})[["rowid", "itemID", "clicked"]]
    cat = pd.read_parquet(D + "catalog.parquet")
cat = cat.drop_duplicates("itemID")
S["clicked"] = S.clicked.fillna(0).astype(int)
fb = fb.copy(); fb["clicked"] = fb.clicked.fillna(0).astype(int)
vf = dict(zip(cat.itemID, cat.valid_from)); vt = dict(zip(cat.itemID, cat.valid_to))
if mode == "r3":  # round-3 catalog validity starts after feedback: ignore validity (as h3)
    allit = set(fb.itemID); vf = {i: -1 for i in allit}; vt = {i: 2**40 for i in allit}
print(mode, "hist", len(fb), "rows", len(x), "rows with slate", S.rowid.nunique(), flush=True)

# cold ranking: most clicked (whole hist), as r3c COLD_RULE clicks
rank = fb[fb.clicked == 1].itemID.value_counts()
rank = rank[rank.index.isin(vf)].index.values[:500]
rf = np.array([vf[i] for i in rank]); rt = np.array([vt[i] for i in rank])
# per user item stats
cl = fb[fb.clicked == 1]
last = cl.groupby(["user_id", "itemID"]).timestamp.agg(lt="max", nc="size").reset_index()
last = last[last.itemID.isin(vf)]
sh = fb[["user_id", "itemID", "timestamp"]].merge(last[["user_id", "itemID", "lt"]], on=["user_id", "itemID"])
since = sh[sh["timestamp"] > sh["lt"]].groupby(["user_id", "itemID"]).size().rename("since")
last = last.merge(since, on=["user_id", "itemID"], how="left"); last["since"] = last.since.fillna(0)
last = last.sort_values(["user_id", "lt"], ascending=[True, False])
last["vf"] = last.itemID.map(vf); last["vt"] = last.itemID.map(vt)
U = {u: (g.itemID.values, g.vf.values, g.vt.values, g["lt"].values, g.since.values) for u, g in last.groupby("user_id", sort=False)}
shown_nc = fb[fb.clicked == 0].groupby(["user_id", "itemID"]).size()
SH = {}
for (u, i), n in shown_nc.items():
    SH.setdefault(u, {})[i] = n
TOPV = None

def cold(u, t, skip_min=1, excl=()):
    ok = (rf <= t) & (t < rt)
    idx = np.flatnonzero(ok)
    if not len(idx):
        return None
    s = SH.get(u, {})
    for i in idx[:80]:
        it = rank[i]
        if s.get(it, 0) >= skip_min or it in excl:
            continue
        return it
    return rank[idx[0]]

rows = []
for u, t, r in zip(x.user_id.values, x.timestamp.values, x.rowid.values):
    d = dict(rowid=r, user_id=u)
    if u in U:
        its, a, b, lt, sn = U[u]
        v = (a <= t) & (t < b)
        d["mr_exp"] = not v[0]
        d["mr_exp_soon"] = v[0] and (b[0] - t) < 86400
        nv = np.flatnonzero(v)
        if len(nv):
            d["A1"] = its[nv[0]]; d["gap"] = (t - lt[nv[0]]) / 3600; d["since1"] = sn[nv[0]]
            d["nclk"] = len(its)
            d["A2"] = its[nv[1]] if len(nv) > 1 else None
            d["coldw"] = cold(u, t, 1, set(its))
    d["cold"] = cold(u, t, 1)
    d["cold0"] = cold(u, t, 10 ** 9)
    d["cold2"] = cold(u, t, 2)
    rows.append(d)
R = pd.DataFrame(rows)
R["warm"] = R.A1.notna()
R["base"] = np.where(R.warm, R.A1, R.cold)
print("warm frac %.3f  mr_exp(warm) %.4f  cold rows %d" % (R.warm.mean(), R[R.warm].mr_exp.mean(), (~R.warm).sum()), flush=True)

users = np.array(sorted(R.user_id.unique())); ui = pd.Series(np.arange(len(users)), index=users)
half = np.array([int(hashlib.md5(u.encode()).hexdigest(), 16) % 2 for u in users])
rng = np.random.default_rng(0); B = 300; bidx = rng.integers(0, len(users), (B, len(users)))
Sk = S.set_index(["rowid", "itemID"]).clicked
Sk = Sk[~Sk.index.duplicated()]

def stats(pick):
    k = pd.MultiIndex.from_arrays([R.rowid.values, pick.astype(object)])
    c = Sk.reindex(k).values
    on = ~np.isnan(c); w = np.nan_to_num(c)
    a = np.zeros((len(users), 3)); ix = ui[R.user_id.values].values
    np.add.at(a, (ix, 0), 1); np.add.at(a, (ix, 1), on); np.add.at(a, (ix, 2), w)
    return a

hasS = R.rowid.isin(set(S.rowid)).values
A0 = stats(R.base.values)

def comp(name, mask, alt):
    m = mask & hasS & pd.notna(alt)
    pick = R.base.values.copy(); pick[m] = np.asarray(alt)[m]
    ch = m & (pick != R.base.values)
    A1 = stats(pick); Bm = stats(np.where(ch, R.base.values, None)); Am = stats(np.where(ch, pick, None))
    n = A0[:, 0].sum()
    dw = (A1[:, 2] - A0[:, 2])          # per user win difference
    bs = dw[bidx].sum(1) / A0[bidx, 0].sum(1)
    d = 100 * dw.sum() / n
    hv = [100 * dw[half == h].sum() / A0[half == h, 0].sum() for h in (0, 1)]
    sg = rng.choice([-1, 1], (B, len(users))); ctl = 100 * (sg * dw).sum(1) / n
    # CTR when shown overall
    c0 = A0[:, 2].sum() / A0[:, 1].sum(); c1 = A1[:, 2].sum() / A1[:, 1].sum()
    bc = A1[bidx, 2].sum(1) / A1[bidx, 1].sum(1) - A0[bidx, 2].sum(1) / A0[bidx, 1].sum(1)
    # on changed rows: base vs alt on-slate and CTR when shown
    nb = ch.sum()
    print(f"{name:22s} chg {nb:6d} ({100*nb/len(R):5.2f}%) | win/row {d:+.3f} (SE {100*bs.std():.3f}) halves {hv[0]:+.3f}/{hv[1]:+.3f} ctl {ctl.mean():+.3f}+-{ctl.std():.3f}"
          f" | CTRshown {100*(c1-c0):+.3f} (SE {100*bc.std():.3f}) | chg rows: onslate base {100*Bm[:,1].sum()/max(nb,1):.1f}% alt {100*Am[:,1].sum()/max(nb,1):.1f}%"
          f" ctr|on base {100*Bm[:,2].sum()/max(Bm[:,1].sum(),1):.2f}% alt {100*Am[:,2].sum()/max(Am[:,1].sum(),1):.2f}%", flush=True)

print(f"base: win/row {100*A0[:,2].sum()/A0[:,0].sum():.3f}%  onslate {100*A0[:,1].sum()/A0[:,0].sum():.1f}%  CTRshown {100*A0[:,2].sum()/max(A0[:,1].sum(),1):.3f}%")
W = R.warm.values; gap = R.gap.fillna(0).values; s1 = R.since1.fillna(0).values
mre = R.mr_exp.fillna(False).astype(bool).values
# (a)
comp("a: mrexp->cold", W & mre, R.coldw.values)
comp("a: mrexp->cold(skip)", W & mre, R.cold.values)
# (b)
for G in (24, 48, 72, 96, 120):
    comp(f"b: gap>{G}h->cold", W & (gap > G), R.coldw.values)
for G in (48, 72):
    comp(f"b: gap>{G}h->A2", W & (gap > G), R.A2.values)
# (c)
for k in (1, 3, 5, 10):
    comp(f"c: since>={k}->A2", W & (s1 >= k), R.A2.values)
    comp(f"c: since>={k}->cold", W & (s1 >= k), R.coldw.values)
# (d)
comp("d: cold noskip", ~W, R.cold0.values)
comp("d: cold skip>=2", ~W, R.cold2.values)
# segments of base performance (e)
seg = pd.DataFrame({"user_id": R.user_id, "hasS": hasS, "warm": W,
                    "gapb": pd.cut(gap, [-1, 6, 24, 48, 72, 120, 1e9]).astype(str), "s1b": pd.cut(s1, [-1, 0, 2, 5, 10, 1e9]).astype(str)})
k = pd.MultiIndex.from_arrays([R.rowid.values, R.base.values.astype(object)]); c = Sk.reindex(k).values
seg["on"] = ~np.isnan(c); seg["w"] = np.nan_to_num(c)
seg = seg[seg.hasS]
for col in ("warm", "gapb", "s1b"):
    q = seg[seg.warm] if col != "warm" else seg
    print(col, q.groupby(col).agg(n=("w", "size"), onslate=("on", "mean"), winrow=("w", "mean")).round(4).to_dict("index"))
R.to_parquet(f"C:/Users/reddy/OneDrive/Desktop/Huawei/work/disc12/L/R_{mode}.parquet")
