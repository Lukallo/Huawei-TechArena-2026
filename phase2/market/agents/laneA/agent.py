"""Lane A OfferModel (GBDT offer scorer) as a market agent. Stage 0 writes recent-or-popular offers at once;
then the model is fitted on HIST.parquet and the offers are overwritten. Set TK_REPO if this folder is copied
outside the repo (it imports phase2/offer and phase2/market/agents from there)."""
import os, sys, time, json
import numpy as np, polars as pl
REPO = os.environ.get("TK_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
sys.path[:0] = [REPO, REPO + "/phase2/offer", REPO + "/phase2/market/agents"]
import offer, offerlib as ol
t0 = time.time()
a = ol.parse_args(); req, hist, fb = ol.load(a)
users = [q["user_id"] for q in req]
ol.write_offers(a.out, users, ol.recent_or_popular(req, hist))
n_items = ol.n_items_of(a, hist, req)
hist = hist.sort(["timestamp", "event_id", "item_id"])
ev = hist.group_by("event_id", maintain_order=True).agg(pl.col("user_id").first(), pl.col("timestamp").first())
emap = {e: k for k, e in enumerate(ev["event_id"].to_list())}
ev_user = ev["user_id"].to_numpy(); ev_ts = ev["timestamp"].to_numpy()
# as-of click histories rebuilt from the history's own clicks (warm-up clicks are not visible here)
clk = {}
cl = hist.filter(pl.col("clicked") == 1)
cmap = dict(zip(cl["event_id"].to_list(), cl["item_id"].to_list()))
hi, ht, ptr = [], [], [0]
for e, u, t in zip(ev["event_id"].to_list(), ev_user, ev_ts):
    h = clk.get(u, [])[-20:]
    hi += [x[0] for x in h]; ht += [x[1] for x in h]; ptr.append(len(hi))
    if e in cmap: clk.setdefault(u, []).append((cmap[e], int(t)))
rows = offer.Rows(np.array([emap[e] for e in hist["event_id"].to_list()]), hist["item_id"].to_numpy(),
                  hist["clicked"].to_numpy().astype(np.int8), ev_user, ev_ts, np.array(ptr), np.array(hi, np.int64),
                  np.array(ht, np.int64), int(max(ev_user.max(), max(users)) + 1), n_items)
m = offer.OfferModel().fit(rows); offer.set_model(m)
hs = [[(i, t, 1) for i, t in zip(q["history_item_ids"], q["history_timestamps"])] for q in req]
cand = offer.candidates(hs, 50); sc = offer.score(hs, cand); pick = offer.policy(sc, cand)
ol.write_offers(a.out, users, pick)
print(f"laneA: {time.time()-t0:.1f}s, picks in history {np.mean([p in q['history_item_ids'] for p,q in zip(pick,req)]):.2f}", flush=True)
