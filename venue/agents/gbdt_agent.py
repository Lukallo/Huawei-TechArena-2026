#!/usr/bin/env python3
"""Venue rung r2 / policy / calibrate: lane A GBDT offer scorer (phase2/offer) as a self-contained market agent.

Contract (phase2/market/ROUNDS.md): python agent.py --requests REQ.jsonl --history HIST.parquet --feedback FB.parquet
--out OFFERS.csv ; one line user_id,item_id per request. Works from any cwd; reads only files in its own folder
(relative to agent.py) plus the inputs the harness passes.

Anytime, value-ordered (toolkit/anytime.py, order=):
  stage -1  pop.json answer (build-time popular item / last click) written before the history is even read
  stage 0   last click, else most clicked item in the run-time history (offerlib.recent_or_popular)
  stage 1   GBDT candidates + score + policy, users upgraded in order of expected gain: the users whose fallback
            item has the LOWEST model probability first (proxy for p_top1 - p_fallback; scoring one item per user
            costs ~1/k of a full pass). A deadline (TIME_LIMIT_S or config limit_s, minus a margin) therefore cuts
            off the users who gain least. Every snapshot is a complete atomic file.
Model files are native (venue_offer.export_native): model_meta.json, model_state.npz, model_gbdt.txt/.meta.
config.json: k, policy ("argmax" | "mnl" | "penalty"), lam, calib (file or null), chunk, limit_s.
"""
import json
import os
import sys
import time

_here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _here)
import numpy as np  # noqa: E402

import offerlib as ol  # noqa: E402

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
fallback = np.array(ol.recent_or_popular(req, hist), np.int64)
ol.write_offers(a.out, users, fallback)
print(f"stage0 written {time.time() - t0:.2f}s ({len(users)} users)", flush=True)

cfg = {"k": 50, "policy": "argmax", "lam": 0.5, "calib": None, "chunk": 2000, "limit_s": 60.0, "margin": 0.15}
cp = os.path.join(_here, "config.json")
if os.path.exists(cp):
    cfg.update(json.load(open(cp)))
import offer  # noqa: E402
import venue_offer as vo  # noqa: E402
from toolkit.anytime import Stage, run_anytime  # noqa: E402

m = vo.load_native(_here)
offer.set_model(m)
cal = json.load(open(os.path.join(_here, cfg["calib"]))) if cfg.get("calib") else None
hs = vo.histories(req)
print(f"model ready {time.time() - t0:.2f}s", flush=True)

# value order: lowest model probability of the fallback item first (unknown items score -inf -> first)
try:
    pf = m.score(hs, fallback[:, None])[:, 0]
    order = np.argsort(np.where(np.isfinite(pf), pf, -1.0), kind="stable")
except Exception as e:  # ordering is an optimisation only
    print(f"value order failed ({type(e).__name__}: {e}); natural order", flush=True)
    order = None


def model_picks(idx):
    idx = np.asarray(idx, np.int64)
    h = [hs[i] for i in idx]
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
    return np.where(np.isfinite(p).any(1), pick, np.nan).astype(float)    # nan = keep the fallback


limit = float(os.environ.get("TIME_LIMIT_S", cfg["limit_s"]))
rep = run_anytime(np.arange(len(users)), [Stage("fallback", lambda idx: fallback[idx].astype(float)),
                                          Stage("gbdt", model_picks)],
                  a.out, ids=users, budget_s=limit, safety_s=max(1.0, cfg["margin"] * limit),
                  chunk_rows=int(cfg["chunk"]), header=("user_id", "item_id"), fmt="csv_int", verbose=False,
                  order=order)
print(f"done {time.time() - t0:.2f}s policy={cfg['policy']} calib={cal['method'] if cal else None} k={cfg['k']} "
      f"rows by stage {rep['rows_by_stage']} value-ordered={order is not None}", flush=True)
