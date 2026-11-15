"""#160 streak wear-out (pre-registered): do users tire of re-clicking their last-clicked item after s clicks in a row?
Data: round-2 labels file = r1 logging (6-8 Jan) + r1 game (9-13 Jan) + r2 game (14-18 Jan), pooled game slates."""
import hashlib, numpy as np, pandas as pd
L = pd.read_csv("C:/ta/data/r2lab/phase-2-round-2-labels.csv.gz")
G1, G2 = 1736380800, 1736812800
L = L.sort_values(["user_id", "timestamp", "event_id"])
ev = L.groupby("event_id", sort=False).agg(u=("user_id", "first"), t=("timestamp", "first"), items=("itemID", list), cl=("clicked", list)).reset_index()
ev["c"] = [next((i for i, x in zip(a, b) if x), None) for a, b in zip(ev["items"], ev.cl)]
ev = ev.sort_values(["u", "t", "event_id"]).reset_index(drop=True)
ev["seg"] = np.where(ev.t < G1, 0, np.where(ev.t < G2, 1, 2)); ev["k"] = ev.groupby(["u", "seg"]).cumcount()
print(f"events {len(ev)}  game-1 {int((ev.seg == 1).sum())}  game-2 {int((ev.seg == 2).sum())}  users {ev.u.nunique()}")
rows = []
for u, g in ev.groupby("u", sort=False):
    last = None; s = 0; lt = {}; miss = 0; kL = {}
    for t, items, c, seg, k in zip(g.t, g["items"], g.c, g.seg, g.k):
        sl = set(items)
        if seg > 0 and last is not None and last in sl:
            order = sorted(lt, key=lt.get, reverse=True); p2 = order[1] if len(order) > 1 else None
            rows.append((u, seg, s, kL[last], (t - lt[last]) / 3600., miss, len(items), k,
                         c == last, c is not None and c != last, c is None,
                         p2 is not None and p2 in sl, c == p2 if p2 is not None else False,
                         (c in lt) if (c is not None and c != last) else False))
        if last is not None and last in sl and c != last: miss += 1
        if c is not None:
            if c == last: s += 1
            else: last, s = c, 1
            miss = 0; lt[c] = t; kL[c] = kL.get(c, 0) + 1
R = pd.DataFrame(rows, columns="u seg s kL gap miss size k cL cOther none p2on cP2 otherPast".split())
R["sb"] = R.s.clip(upper=5); R["lg"] = np.log1p(R.gap)
print(f"rows with last click on slate: {len(R)} (game-1 {int((R.seg == 1).sum())}, game-2 {int((R.seg == 2).sum())}); streak dist {R.sb.value_counts().sort_index().to_dict()}")
users = R.u.unique(); gi = R.groupby("u").indices; rng = np.random.default_rng(0)
BI = [np.concatenate([gi[x] for x in rng.choice(users, len(users))]) for _ in range(200)]

print("\n== 1a. raw P(click L | L shown) by streak s (user-bootstrap SE)")
f = lambda d: d.groupby("sb").cL.mean().reindex(range(1, 6)).to_numpy()
raw = f(R); se = np.nanstd([f(R.iloc[b]) for b in BI], 0); n = R.sb.value_counts().sort_index().to_numpy()
for s_, v, e, nn in zip(range(1, 6), raw, se, n): print(f"   s={s_}{'+' if s_ == 5 else ' '}  {100 * v:5.2f}% +- {100 * e:.2f}  (n {nn})")

def design(d):
    X = np.c_[np.ones(len(d)), d.sb, d.lg, np.log1p(d.miss), np.log1p(d["size"]), np.log1p(d.k), (d.seg == 2)]
    return X, d.cL.to_numpy(float)
names = ["const", "streak s (1..5+)", "log1p(gap h)", "log1p(misses)", "log1p(slate size)", "log1p(event idx in round)", "round-2 game"]
def logit(d):
    X, y = design(d); b = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-X @ b)); b += np.linalg.solve(X.T @ (X * (p * (1 - p))[:, None]) + 1e-6 * np.eye(len(b)), X.T @ (y - p))
    return b
def fe(d):
    X, y = design(d); X = X[:, 1:-1] if X.shape[1] > 2 else X  # drop const; keep seg out (absorbed poorly), user-demean
    df = pd.DataFrame(np.c_[X, y]); df["u"] = d.u.to_numpy(); m = df.groupby("u").transform("mean"); Z = (df.drop(columns="u") - m).to_numpy()
    Xd, yd = Z[:, :-1], Z[:, -1]; return np.linalg.lstsq(Xd, yd, rcond=None)[0]
b = logit(R); bs = np.array([logit(R.iloc[x]) for x in BI]); se = bs.std(0)
print("\n== 1b. adjusted logit P(click L)")
for nm, v, e in zip(names, b, se): print(f"   {nm:26s} {v:+.3f} +- {e:.3f} (z {v / e:+.1f})")
bf = fe(R); bfs = np.array([fe(R.iloc[x]) for x in BI]); sef = bfs.std(0)
print("== 1c. within-user (user fixed-effect LPM), pts per unit")
for nm, v, e in zip(names[1:-1], bf, sef): print(f"   {nm:26s} {100 * v:+.3f} +- {100 * e:.3f} pts (z {v / e:+.1f})")

print("\n== 2. switch hazard: clicked events with L on slate -> share NOT L, by s; where it went")
C = R[~R.none]
f2 = lambda d: d.groupby("sb").cOther.mean().reindex(range(1, 6)).to_numpy()
sw = f2(C)
cu = C.u.unique(); cgi = C.groupby("u").indices; CB = [np.concatenate([cgi[x] for x in rng.choice(cu, len(cu))]) for _ in range(200)]
swe = np.nanstd([f2(C.iloc[x]) for x in CB], 0)
dest = C[C.cOther].groupby("sb").otherPast.mean().reindex(range(1, 6))
for s_, v, e, dp, nn in zip(range(1, 6), sw, swe, dest, C.sb.value_counts().sort_index()):
    print(f"   s={s_}{'+' if s_ == 5 else ' '}  switch {100 * v:5.1f}% +- {100 * e:.1f}  (n {nn}); of switches, to another past click {100 * dp:.0f}%")

print("\n== 3. pick test: fit s* on game-1, score on game-2")
g1 = R[R.seg == 1]
pl = g1.groupby("sb").cL.mean(); p2 = g1[g1.p2on].groupby("sb").cP2.mean()
print("   game-1 P(click L | L shown) by s:", (100 * pl).round(2).to_dict())
print("   game-1 P(click 2nd-most-recent | it shown, L shown) by s:", (100 * p2).round(2).to_dict(), " n", g1[g1.p2on].sb.value_counts().sort_index().to_dict())
cand = [s_ for s_ in range(1, 6) if s_ in p2.index and p2[s_] > pl[s_]]
if not cand:
    print("   no s* in game-1 (L beats the 2nd-most-recent past click at every streak): pick test not run (pre-registered)")
else:
    sstar = min(cand); print(f"   s* = {sstar}; scoring rotate-at-s* vs always-L on game-2 (win on clicked rows where pick on slate)")
    g2 = R[(R.seg == 2) & ~R.none]
    a = g2.assign(win=g2.cL, on=True); bpol = g2.assign(on=np.where(g2.sb >= sstar, g2.p2on, True), win=np.where(g2.sb >= sstar, g2.cP2, g2.cL))
    bpol = bpol[bpol.on]
    def wr(d): x = d.groupby("u").win.agg(["sum", "size"]); return x
    A, Bv = wr(a), wr(bpol); uu = sorted(set(A.index) | set(Bv.index)); ix = {x: i for i, x in enumerate(uu)}
    def arr(x): z = np.zeros((len(uu), 2)); z[[ix[q] for q in x.index]] = x.to_numpy(); return z
    za, zb = arr(A), arr(Bv); r_ = lambda z: z[:, 0].sum() / z[:, 1].sum()
    bi = np.random.default_rng(1).integers(0, len(uu), (300, len(uu))); d = r_(zb) - r_(za); ds = np.std([r_(zb[q]) - r_(za[q]) for q in bi])
    h = np.array([int(hashlib.md5(x.encode()).hexdigest(), 16) % 2 for x in uu]); hv = [r_(zb[h == q]) - r_(za[h == q]) for q in (0, 1)]
    print(f"   always-L {100 * r_(za):.2f}%  rotate {100 * r_(zb):.2f}%  diff {100 * d:+.2f} +- {100 * ds:.2f} pts  halves {100 * hv[0]:+.2f}/{100 * hv[1]:+.2f}")

print("\n== 4 (descriptive, not pre-registered): misses since the last click of L -> P(click L) vs P(click 2nd-most-recent), both shown")
R["mb"] = R.miss.clip(upper=5)
both = R[R.p2on]
t = pd.DataFrame({"P(click L)": both.groupby("mb").cL.mean(), "P(click 2nd)": both.groupby("mb").cP2.mean(), "n": both.groupby("mb").size(),
                  "P(click L) all rows": R.groupby("mb").cL.mean(), "n all": R.groupby("mb").size()})
bu = both.u.unique(); bgi = both.groupby("u").indices
bb = [both.iloc[np.concatenate([bgi[x] for x in rng.choice(bu, len(bu))])] for _ in range(200)]
t["diff L-2nd"] = t["P(click L)"] - t["P(click 2nd)"]
t["diff SE"] = np.nanstd([(d.groupby("mb").cL.mean() - d.groupby("mb").cP2.mean()).reindex(t.index).to_numpy() for d in bb], 0)
print((t * [100, 100, 1, 100, 1, 100, 100]).round(2).to_string())
