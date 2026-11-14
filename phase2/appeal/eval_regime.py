"""Lane A training regime on a longer history: standard (the default once the span >= 4 days) vs short (forced),
within-slate AUC on the last day's clicked slates, paired user bootstrap. usage: eval_regime.py EVENTS.jsonl [seeds]
(EVENTS = all feedback events; the last calendar day is held out)."""
import sys, os, json, time, numpy as np, pandas as pd
R0 = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path[:0] = [R0, os.path.join(R0, "phase2", "offer"), os.path.join(R0, "venue", "agents")]
import polars as pl, offer
fb = pd.read_json(sys.argv[1], lines=True, convert_dates=False, dtype={"user_id": str, "event_id": str})
fb = fb.drop_duplicates("event_id", keep="last")
seeds = [int(s) for s in (sys.argv[2] if len(sys.argv) > 2 else "0,1").split(",")]
day = 86400; cut = (int(fb.timestamp.max()) // day) * day
tr, ev = fb[fb.timestamp < cut], fb[(fb.timestamp >= cut) & fb.clicked_item.notna()].reset_index(drop=True)
keys = sorted({i for l in tr.displayed_items for i in l} | set(tr.clicked_item.dropna()))
k2d = {k: i for i, k in enumerate(keys)}; nI = len(keys)
users = {u: i for i, u in enumerate(sorted(set(fb.user_id)))}
E, U, I, T, C = [], [], [], [], []
for e, (u, t, d, c) in enumerate(zip(tr.user_id, tr.timestamp, tr.displayed_items, tr.clicked_item)):
    items = list(dict.fromkeys(d)) + ([c] if c is not None and c == c and c not in d else [])
    for it in items:
        E.append(e); U.append(users[u]); I.append(k2d[it]); T.append(int(t)); C.append(int(it == c))
hist = pl.DataFrame({"event_id": E, "user_id": U, "item_id": I, "timestamp": T, "clicked": np.array(C, np.int8)})
print(f"train events {len(tr)} ({(cut - tr.timestamp.min()) / day:.1f} d), held-out clicked slates {len(ev)}", flush=True)
import venue_offer as vo
def fit(seed, train_days):
    orig = offer.OfferModel.__init__
    def init(self, *a, **k):
        k["train_days"] = train_days; orig(self, *a, **k)
    offer.OfferModel.__init__ = init
    try:
        return vo.fit_model(hist, [], nI, seed=seed)
    finally:
        offer.OfferModel.__init__ = orig
H = {}
for u, c, t in zip(tr.user_id, tr.clicked_item, tr.timestamp):
    if c is not None and c == c: H.setdefault(u, []).append((k2d[c], int(t), 1))
hs = [H.get(u, [])[-50:] for u in ev.user_id]
K = max(len(l) for l in ev.displayed_items)
cand = np.full((len(ev), K), -1, np.int64)
for r, l in enumerate(ev.displayed_items):
    for j, x in enumerate(l): cand[r, j] = k2d.get(x, -1)
clk = np.array([k2d.get(c, -2) for c in ev.clicked_item])
S = {}
for name, td in (("standard", 3.0), ("short", 99.0)):
    L = []
    for sd in seeds:
        t = time.time(); m = fit(sd, td); p = np.clip(np.asarray(m.score(hs, cand), float), 1e-6, 1 - 1e-6)
        L.append(np.log(p / (1 - p))); print(f"{name} seed {sd}: {time.time() - t:.0f}s", flush=True)
    S[name] = np.mean(L, 0)
uk = pd.Index(sorted(ev.user_id.unique())); uu = uk.get_indexer(ev.user_id)
def peruser(sc):
    w = np.zeros(len(uk)); n = np.zeros(len(uk))
    for r in range(len(ev)):
        ci = np.flatnonzero(cand[r] == clk[r])
        if len(ci) == 0: continue
        x = sc[r, ci[0]]
        for j in range(K):
            if j != ci[0] and cand[r, j] >= 0 and np.isfinite(sc[r, j]):
                n[uu[r]] += 1; w[uu[r]] += 1.0 if x > sc[r, j] else (0.5 if x == sc[r, j] else 0.0)
    return w, n
R = {k: peruser(v) for k, v in S.items()}
us = np.flatnonzero(R["standard"][1] > 0)
Wb = np.random.default_rng(0).multinomial(len(us), np.ones(len(us)) / len(us), size=1000)
bt = {k: (Wb @ w[us]) / (Wb @ n[us]) for k, (w, n) in R.items()}
for k, (w, n) in R.items(): print(f"{k:9s} AUC {w[us].sum() / n[us].sum():.4f}")
d = bt["standard"] - bt["short"]; print(f"standard - short: {d.mean():+.4f} +- {d.std():.4f} (z {d.mean() / max(d.std(), 1e-12):.1f})")
