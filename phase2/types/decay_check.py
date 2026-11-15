"""#160 follow-up: is the click decay with the user's event index a generator mechanism or a logging artefact?
Logging (r1, r3) vs round-1 game slates inside round-2 feedback. Per-event any-click rate and per-item rate, by index."""
import glob, numpy as np, pandas as pd
def ev_table(d):
    e = d.groupby(["user_id", "event_id"], sort=False).agg(t=("timestamp", "min"), c=("clicked", "max"), n=("clicked", "size")).reset_index()
    e = e.sort_values(["user_id", "t", "event_id"]); e["k"] = e.groupby("user_id").cumcount()
    e["t_first"] = e.groupby("user_id").t.transform("min"); return e
def boot(e, col, bins, nb=200, seed=0):
    e = e.assign(b=pd.cut(e[col], bins, right=False)); g = e.groupby(["user_id", "b"], observed=True).agg(c=("c", "sum"), m=("c", "size")).reset_index()
    users = g.user_id.unique(); pv = g.pivot(index="user_id", columns="b", values=["c", "m"]).fillna(0)
    C, M = pv["c"].to_numpy(), pv["m"].to_numpy(); rng = np.random.default_rng(seed); bs = []
    for _ in range(nb):
        ix = rng.integers(0, len(C), len(C)); bs.append(C[ix].sum(0) / np.maximum(M[ix].sum(0), 1))
    return pd.DataFrame({"rate": C.sum(0) / M.sum(0), "se": np.std(bs, 0), "events": M.sum(0).astype(int)}, index=pv["c"].columns)
BINS = [0, 1, 2, 4, 6, 11, 21, 51, 101, 1000]
r1 = pd.read_parquet("C:/ta/data/r1in/feedback_long.parquet")
r3 = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob("C:/ta/data/r3in/feedback_long.part*.parquet"))])
r2 = pd.read_parquet("C:/ta/data/r2in/feedback_long.parquet")
G0 = 1736380800  # 9 Jan: round-1 game window start
for name, d in (("r1 logging (20 ev/user)", r1), ("r3 logging (100 ev/user)", r3)):
    e = ev_table(d); print(f"\n== {name}: any-click per slate by user event index (slate size 3 only)")
    print(boot(e[e.n == 3], "k", BINS).round(4).to_string())
# is it event index or time since the user's first event? r3: within index band, by hours since first event
e3 = ev_table(r3); e3["h"] = (e3.t - e3.t_first) / 3600
e3s = e3[(e3.n == 3) & (e3.k.between(10, 30))]
print("\n== r3 logging, events 10-30 only: click rate by hours since the user's first event (index fixed-ish)")
print(boot(e3s, "h", [0, 6, 12, 24, 36, 48, 80]).round(4).to_string())
e3s = e3[(e3.n == 3) & (e3.h.between(24, 48))]
print("\n== r3 logging, 24-48 h after first event only: click rate by event index (time fixed-ish)")
print(boot(e3s, "k", [0, 11, 21, 31, 51, 71, 101]).round(4).to_string())
# round-1 game slates inside round-2 feedback
e2 = ev_table(r2); lg = e2[e2.t < G0]; gm = e2[e2.t >= G0].copy()
nlog = lg.groupby("user_id").size(); gm["k_game"] = gm.groupby("user_id").cumcount(); gm["k_all"] = gm.user_id.map(nlog).fillna(0) + gm.k_game
print(f"\n== round-1 GAME slates (in r2 feedback): {len(gm)} events, {gm.user_id.nunique()} users, game events/user median {gm.groupby('user_id').size().median():.0f}; slate size dist {gm.n.value_counts().sort_index().to_dict()}")
print("logging part of r2 feedback (= r1 logging), any-click overall:", round(lg.c.mean(), 4), " game any-click overall:", round(gm.c.mean(), 4))
print("\ngame any-click by game index (all slate sizes):"); print(boot(gm, "k_game", [0, 1, 2, 4, 6, 11, 16, 21, 40]).round(4).to_string())
print("\ngame any-click by game index, slates of size 3-4 only:"); print(boot(gm[gm.n.between(3, 4)], "k_game", [0, 1, 2, 4, 6, 11, 16, 21, 40]).round(4).to_string())
print("\ngame any-click by slate size:"); print(gm.groupby("n").c.agg(["mean", "size"]).round(4).to_string())
# compare the game rate with what the logging decay curve predicts at the same global index
lgc = ev_table(r1); lgc = lgc[lgc.n == 3]
print("\nr1 logging at its last indices (15-19):", round(lgc[lgc.k.between(15, 19)].c.mean(), 4))
# new users in the game (no logging history): do they show the 'first event' spike?
new = gm[gm.user_id.map(nlog).isna()]
print(f"\nusers new in the game (no logging events): {new.user_id.nunique()}; their any-click by game index:")
if len(new): print(boot(new, "k_game", [0, 1, 2, 4, 6, 11, 21, 40]).round(4).to_string())

# ---- selectivity in the game: per-impression click rate by item appeal (r1 logging CTR) x game index
print("\n== selectivity: round-1 game impressions, click rate by item appeal tercile (appeal = item CTR in r1 logging, >=30 shows) x game index")
st = r1.groupby("itemID").clicked.agg(["sum", "size"]); st = st[st["size"] >= 30]; app = (st["sum"] / st["size"])
gi = r2[r2.timestamp >= G0].merge(gm[["event_id", "k_game", "n"]], on="event_id")
gi = gi[gi.itemID.isin(app.index)].copy(); gi["app"] = pd.qcut(gi.itemID.map(app), 3, labels=["low", "mid", "high"])
gi["kb"] = pd.cut(gi.k_game, [0, 1, 3, 6, 11, 40], right=False)
t = gi.groupby(["kb", "app"], observed=True).clicked.mean().unstack(); t["high/low"] = t["high"] / t["low"]
print(t.round(4).to_string()); print("impressions per cell min", gi.groupby(["kb", "app"], observed=True).size().min())
lg1 = r1.merge(ev_table(r1)[["event_id", "k"]], on="event_id"); lg1 = lg1[lg1.itemID.isin(app.index)].copy()
lg1["app"] = pd.qcut(lg1.itemID.map(app), 3, labels=["low", "mid", "high"]); lg1["kb"] = pd.cut(lg1.k, [0, 1, 3, 6, 11, 40], right=False)
t2 = lg1.groupby(["kb", "app"], observed=True).clicked.mean().unstack(); t2["high/low"] = t2["high"] / t2["low"]
print("same table, r1 LOGGING (appeal in-sample, so ratios are inflated; compare shape only):"); print(t2.round(4).to_string())
# bootstrap SE of the high/low ratio at game index 0 vs 11+
users = gi.user_id.unique(); gix = gi.groupby("user_id").indices; rng = np.random.default_rng(0); R0, R1 = [], []
for _ in range(200):
    d = gi.iloc[np.concatenate([gix[u] for u in rng.choice(users, len(users))])]
    m = d.groupby(["kb", "app"], observed=True).clicked.mean().unstack(); r = m["high"] / m["low"]
    R0.append(r.iloc[0]); R1.append(r.iloc[-1])
print(f"game high/low ratio at index 0: {t['high/low'].iloc[0]:.2f} +- {np.std(R0):.2f}; at index 11+: {t['high/low'].iloc[-1]:.2f} +- {np.std(R1):.2f}; diff SE {np.std(np.array(R1) - np.array(R0)):.2f}")

# ---- same, split by whether the item is the user's own past click (clicked in r1 logging) -> removes the teams' selection
pc = set(zip(r1[r1.clicked == 1].user_id, r1[r1.clicked == 1].itemID))
gi["own"] = [(u, i) in pc for u, i in zip(gi.user_id, gi.itemID)]
print(f"\n== game impressions that are the user's own logging click: {gi.own.mean():.1%} of impressions, {gi[gi.clicked == 1].own.mean():.1%} of game clicks")
for own in (False, True):
    s = gi[gi.own == own]; t = s.groupby(["kb", "app"], observed=True).clicked.mean().unstack(); t["high/low"] = t["high"] / t["low"]
    t["n_min"] = s.groupby(["kb", "app"], observed=True).size().unstack().min(1)
    print(f"-- {'OWN past click (re-offer)' if own else 'FRESH item (not a past click of this user)'}"); print(t.round(4).to_string())
s = gi[~gi.own]; users = s.user_id.unique(); six = s.groupby("user_id").indices; R0, R1 = [], []
for _ in range(200):
    d = s.iloc[np.concatenate([six[u] for u in rng.choice(users, len(users))])]
    m = d.groupby(["kb", "app"], observed=True).clicked.mean().unstack(); r = m["high"] / m["low"]; R0.append(r.iloc[0]); R1.append(r.iloc[-1])
t = s.groupby(["kb", "app"], observed=True).clicked.mean().unstack(); r = t["high"] / t["low"]
print(f"fresh-item high/low ratio: game index 0 {r.iloc[0]:.2f} +- {np.std(R0):.2f}, index 11+ {r.iloc[-1]:.2f} +- {np.std(R1):.2f}, change SE {np.std(np.array(R1) - np.array(R0)):.2f}")
# fresh-item any-click scale by game index (the reset, without re-offers)
print("fresh-item per-impression click rate by game index:", s.groupby("kb", observed=True).clicked.mean().round(4).to_dict())
print("own-past-click per-impression click rate by game index:", gi[gi.own].groupby("kb", observed=True).clicked.mean().round(4).to_dict())

# ---- user-bootstrap SEs: per-impression click rate, own past click vs fresh, game index 0-2 vs 11+
def ub(s, nb=300, seed=1):
    g = s.groupby("user_id").clicked.agg(["sum", "size"]).to_numpy(); r = np.random.default_rng(seed); b = []
    for _ in range(nb):
        ix = r.integers(0, len(g), len(g)); b.append(g[ix, 0].sum() / g[ix, 1].sum())
    return g[:, 0].sum() / g[:, 1].sum(), np.std(b), int(g[:, 1].sum())
for own in (True, False):
    for lo, hi in ((0, 3), (11, 40)):
        v, e, n = ub(gi[(gi.own == own) & gi.k_game.between(lo, hi - 1)])
        print(f"SE  {'own past click' if own else 'fresh item    '} game index {lo}-{hi - 1}: {100 * v:.2f}% +- {100 * e:.2f} (n {n})")
