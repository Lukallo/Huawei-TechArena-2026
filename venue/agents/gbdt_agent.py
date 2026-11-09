#!/usr/bin/env python3
"""Venue rung r2 / policy / calibrate: lane A GBDT offer scorer (phase2/offer) as a self-contained market agent.

Contract (phase2/market/ROUNDS.md): python agent.py --requests REQ.jsonl --history HIST.parquet --feedback FB.parquet
--out OFFERS.csv ; one line user_id,item_id per request. Anytime: stage 0 (last click, else popular) is written at
once; then users are upgraded chunk by chunk with atomic rewrites, so a SIGKILL at the limit keeps the best so far.
config.json (written by venue/build.py): k (candidates), policy ("argmax" | "mnl" | "penalty"), lam, calib (file or
null), chunk. model.pkl = the OfferModel trained at build time; if it is missing the model is fitted here (slow).
"""
import json
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
import numpy as np  # noqa: E402

import offerlib as ol  # noqa: E402
import venue_offer as vo  # noqa: E402

t0 = time.time()
a = ol.parse_args()
with open(a.requests) as f:
    req = [json.loads(x) for x in f if x.strip()]
users = np.array([q["user_id"] for q in req], np.int64)
pp = os.path.join(_here, "pop.json")
if os.path.exists(pp):              # earliest answer: build-time popular item, before the history is even read
    top = json.load(open(pp))["top"]
    if top:
        ol.write_offers(a.out, users, [int(q["history_item_ids"][-1]) if q["history_item_ids"] else int(top[0])
                                       for q in req])
        print(f"stage-1 (pop.json) written {time.time() - t0:.2f}s", flush=True)
req, hist, fb = ol.load(a)
picks = np.array(ol.recent_or_popular(req, hist), np.int64)
ol.write_offers(a.out, users, picks)
print(f"stage0 written {time.time() - t0:.2f}s ({len(users)} users)", flush=True)

cfg = {"k": 50, "policy": "argmax", "lam": 0.5, "calib": None, "chunk": 5000}
cp = os.path.join(_here, "config.json")
if os.path.exists(cp):
    cfg.update(json.load(open(cp)))
import offer  # noqa: E402

mp = os.path.join(_here, "model.pkl")
if os.path.exists(mp):
    m = offer.OfferModel.load(mp)
else:
    print("model.pkl missing: fitting at inference time", flush=True)
    m = vo.fit_model(hist, req, ol.n_items_of(a, hist, req), max_rounds=cfg.get("max_rounds", 3000))
offer.set_model(m)
cal = json.load(open(os.path.join(_here, cfg["calib"]))) if cfg.get("calib") else None
print(f"model ready {time.time() - t0:.2f}s", flush=True)
hs = vo.histories(req)
C = int(cfg["chunk"])
for s in range(0, len(users), C):
    h = hs[s:s + C]
    cand = m.candidates(h, int(cfg["k"]))
    p = m.score(h, cand)
    if cal is not None:
        p = vo.calib_apply(cal, p)
    if cfg["policy"] == "mnl":
        pick = ol.policy_mnl(p, cand, vo.rival_prob(m, h, cand))
    elif cfg["policy"] == "penalty":
        pick = ol.policy(p, cand, vo.rival_prob(m, h, cand), float(cfg["lam"]))
    else:
        pick = offer.policy(p, cand)
    ok = np.isfinite(p).any(1)
    picks[s:s + C] = np.where(ok, pick, picks[s:s + C])
    ol.write_offers(a.out, users, picks)
print(f"done {time.time() - t0:.2f}s policy={cfg['policy']} calib={cal['method'] if cal else None} "
      f"k={cfg['k']} picks-in-history {np.mean([p in q['history_item_ids'] for p, q in zip(picks, req)]):.2f}",
      flush=True)
