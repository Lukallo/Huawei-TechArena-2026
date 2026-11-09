"""Lane A OfferModel (GBDT offer scorer) as a market agent. Stage 0 writes recent-or-popular offers at once;
then the model is fitted on HIST.parquet and the offers are overwritten. Set TK_REPO if this folder is copied
outside the repo (it imports phase2/offer and phase2/market/agents from there).
Knob (env, for the sweep's variants): LANEA_RANK=j offers the (j+1)-th best item (default 0 = the best)."""
import os, sys, time
import numpy as np
REPO = os.environ.get("TK_REPO", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")))
sys.path[:0] = [REPO, REPO + "/phase2/offer", REPO + "/phase2/market/agents"]
import offerlib as ol
import lanea_lib as la
t0 = time.time()
a = ol.parse_args(); req, hist, fb = ol.load(a)
users = [q["user_id"] for q in req]
ol.write_offers(a.out, users, ol.recent_or_popular(req, hist))
n_items = ol.n_items_of(a, hist, req)
m = la.fit(hist, n_items)          # n_users from the history: clone0 rivals are exact twins
cand, p = la.ranked(m, req, 50)
pick = la.pick_rank(cand, p, int(os.environ.get("LANEA_RANK", "0")))
ol.write_offers(a.out, users, pick)
print(f"laneA: {time.time()-t0:.1f}s, picks in history {np.mean([p in q['history_item_ids'] for p,q in zip(pick,req)]):.2f}", flush=True)
