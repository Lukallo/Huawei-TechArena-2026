"""#160: three round-3 checks on whether 're-offer the last click' could break in the scoring window (pre-registered).
1 gap extrapolation, 2 re-offer vs fresh by event index, 3 niche vs popular past click (+ day-2 pick test)."""
import glob, hashlib, numpy as np, pandas as pd
D = "C:/ta/data/r3in"
fb = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(D + "/feedback_long.part*.parquet"))], ignore_index=True)
fb = fb.sort_values(["user_id", "timestamp", "event_id"]).reset_index(drop=True)
T0 = fb.timestamp.min(); fb["day"] = (fb.timestamp - T0) // 86400
ek = fb.drop_duplicates("event_id")[["event_id", "user_id", "timestamp"]].copy(); ek["k"] = ek.groupby("user_id").cumcount()
fb = fb.merge(ek[["event_id", "k"]], on="event_id")
# leave-user-out appeal from days 0-1 (smoothed CTR, prior 50 shows)
h = fb[fb.day < 2]; it = h.groupby("itemID").clicked.agg(["sum", "size"]); ui = h.groupby(["user_id", "itemID"]).clicked.agg(["sum", "size"])
p0 = h.clicked.mean()
def appeal(users, items):
    key = pd.MultiIndex.from_arrays([users, items]); o = ui.reindex(key).fillna(0).to_numpy(); t = it.reindex(items).fillna(0).to_numpy()
    return (t[:, 0] - o[:, 0] + 50 * p0) / (t[:, 1] - o[:, 1] + 50)
fb["app"] = appeal(fb.user_id.to_numpy(), fb.itemID.to_numpy())

# one pass: re-shows with gap, event index now, event index at the click
a = fb[["user_id", "timestamp", "itemID", "clicked", "k", "day", "app"]].to_numpy()
rec, fresh = [], []
i, n = 0, len(a)
while i < n:
    u = a[i, 0]; last = {}; kc = {}
    while i < n and a[i, 0] == u:
        t = a[i, 1]; j = i
        while j < n and a[j, 0] == u and a[j, 1] == t: j += 1
        cl = []
        for r in range(i, j):
            itm = a[r, 2]
            if itm in last: rec.append((u, a[r, 5], a[r, 3], (t - last[itm]) / 3600., a[r, 4], kc[itm], a[r, 6]))
            else: fresh.append((u, a[r, 5], a[r, 3], a[r, 4]))
            if a[r, 3]: cl.append((itm, a[r, 4]))
        for itm, k in cl: last[itm] = t; kc[itm] = k
        i = j
R = pd.DataFrame(rec, columns="u day c gap k kc app".split()); F = pd.DataFrame(fresh, columns="u day c k".split())
def ub(df, by, nb=300, seed=0):
    g = df.groupby(["u", by], observed=True).c.agg(["sum", "size"]).unstack(fill_value=0)
    S, M = g["sum"].to_numpy(), g["size"].to_numpy(); r = np.random.default_rng(seed); b = []
    for _ in range(nb):
        ix = r.integers(0, len(S), len(S)); b.append(S[ix].sum(0) / np.maximum(M[ix].sum(0), 1))
    return pd.DataFrame({"rate": S.sum(0) / M.sum(0), "se": np.std(b, 0), "n": M.sum(0)}, index=g["sum"].columns)

print("== 1. re-click by hours since the click (12 h buckets)")
R["gb"] = pd.cut(R.gap, [0, 12, 24, 36, 48, 60, 72], right=False)
print((ub(R, "gb") * [100, 100, 1]).round(2).to_string())
fd2 = F[F.day == 2].c.mean(); top = fb[fb.day == 2]; topi = it.assign(r=(it["sum"] + 50 * p0) / (it["size"] + 50)).sort_values("r").index[-20:]
ftop = top[top.itemID.isin(topi)].clicked.mean()
print(f"fresh-item rate day 2 {100 * fd2:.2f}%;  top-20 appeal items on day 2 {100 * ftop:.2f}%")
def fitx(d):
    d = d[d.gap >= 12]; X = np.c_[np.ones(len(d)), np.log(d.gap)]; y = d.c.to_numpy(float); b = np.zeros(2)
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ b)); b += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(2), X.T @ (y - p))
    return np.array([1 / (1 + np.exp(-(b[0] + b[1] * np.log(g)))) for g in (72, 96, 120, 168)])
v = fitx(R); us = R.u.unique(); gi = R.groupby("u").indices; r = np.random.default_rng(1)
bs = np.array([fitx(R.iloc[np.concatenate([gi[x] for x in r.choice(us, len(us))])]) for _ in range(200)])
for g, x, e in zip((72, 96, 120, 168), v, bs.std(0)):
    print(f"   extrapolated re-click at {g:3d} h: {100 * x:.2f}% +- {100 * e:.2f}  (vs top fresh {100 * ftop:.2f}%, x{x / ftop:.1f})")

print("\n== 2. per-impression click rate by the user's event index: re-shown past click vs fresh item")
bins = [0, 6, 11, 21, 51, 101]
R["kb"] = pd.cut(R.k, bins, right=False); F["kb"] = pd.cut(F.k, bins, right=False)
a1, a2 = ub(R, "kb"), ub(F, "kb")
print(pd.concat({"re-show": a1 * [100, 100, 1], "fresh": a2 * [100, 100, 1]}, axis=1).round(3).to_string())
print("ratio re-show/fresh:", (a1.rate / a2.rate).round(2).to_dict())

print("\n== 3. niche vs popular past click")
R["at"] = pd.qcut(R.app.rank(method="first"), 3, labels=["low", "mid", "high"])
R["gb2"] = pd.cut(R.gap, [0, 6, 24, 48, 1e9], right=False)
print("re-click % by appeal tercile x gap:"); print((R.groupby(["gb2", "at"], observed=True).c.mean().unstack() * 100).round(2).to_string())
def lg(d):
    X = np.c_[np.ones(len(d)), np.log1p(d.gap), (d.app - R.app.mean()) / R.app.std(), np.log1p(d.kc)]; y = d.c.to_numpy(float); b = np.zeros(4)
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ b)); b += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(4), X.T @ (y - p))
    return b
b = lg(R); bs = np.array([lg(R.iloc[np.concatenate([gi[x] for x in r.choice(us, len(us))])]) for _ in range(200)]); se = bs.std(0)
for nme, x, e in zip(["const", "log1p(gap h)", "appeal (z, leave-user-out)", "log1p(event index at the click)"], b, se):
    print(f"   {nme:34s} {x:+.3f} +- {e:.3f} (z {x / e:+.1f})")

print("\n== 3b. pick test, harness3 day-2 replay (history < day 2)")
hc = fb[(fb.day < 2) & (fb.clicked == 1)].groupby(["user_id", "itemID"]).agg(t=("timestamp", "max"), app=("app", "mean")).reset_index()
lastp = hc.sort_values(["user_id", "t"]).groupby("user_id").last()
hc = hc.merge(lastp.t.rename("tl"), left_on="user_id", right_index=True)
el = hc[hc.t >= hc.tl - 24 * 3600]
niche = el.sort_values(["user_id", "app", "t"], ascending=[True, True, False]).groupby("user_id").itemID.first()
P = {"last": lastp.itemID, "niche": niche}
print("users whose pick differs:", int((P["niche"] != P["last"].reindex(P["niche"].index)).sum()), "of", len(P["last"]))
te = fb[fb.day == 2]
def val(pick):
    m = te.merge(pick.rename("pick"), left_on="user_id", right_index=True); m = m[m.itemID == m.pick]
    return m.groupby("user_id").clicked.agg(["sum", "size"])
V = {k: val(p) for k, p in P.items()}; uu = sorted(set(V["last"].index) | set(V["niche"].index)); ix = {x: q for q, x in enumerate(uu)}
A = {}
for k, vv in V.items():
    z = np.zeros((len(uu), 2)); z[[ix[x] for x in vv.index]] = vv.to_numpy(); A[k] = z
half = np.array([int(hashlib.md5(x.encode()).hexdigest(), 16) % 2 for x in uu]); bi = np.random.default_rng(0).integers(0, len(uu), (300, len(uu)))
def rt(z): return z[:, 0].sum() / z[:, 1].sum()
dv = rt(A["niche"]) - rt(A["last"]); db = [rt(A["niche"][q]) - rt(A["last"][q]) for q in bi]
hv = [rt(A["niche"][half == q]) - rt(A["last"][half == q]) for q in (0, 1)]
print(f"   last {100 * rt(A['last']):.3f}% ({int(A['last'][:, 1].sum())} matches)  niche {100 * rt(A['niche']):.3f}% ({int(A['niche'][:, 1].sum())})  "
      f"diff {100 * dv:+.3f} +- {100 * np.std(db):.3f} pp  halves {100 * hv[0]:+.3f}/{100 * hv[1]:+.3f}")
