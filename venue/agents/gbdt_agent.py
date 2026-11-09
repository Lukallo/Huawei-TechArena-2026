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
Model files are native (venue_offer.export_native): model_meta.json (structure), model_state.npz (arrays), model_gbdt_<k>.txt/.json/.cbm (boosters).
config.json: k, policy, lam, calib (file or null), value (npy of per-item values or null), chunk, limit_s.
Policies (venue_policy.py = port of the market-v3 sweep code):
  "mask"      DEFAULT (laneA_mask): lane A's best item after masking the items this user rejected or skipped from us
              before, read from the released feedback file passed at run time (our own rows, response 0)
  "mnlclone"  switch rule (laneA_mnlclone): keep the best unless a likely clone makes the 2nd/3rd worth more
  "argmax"    plain lane A best (r2); "mnl" / "penalty": heuristic rival model (policy, calibrate rungs)
  value       with "mask"/"argmax": maximise value * p (laneA_w) instead of p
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
import venue_policy as vp  # noqa: E402
from toolkit.anytime import Stage, run_anytime  # noqa: E402

m = vo.load_native(_here)
offer.set_model(m)
bad = (fallback < 0) | (fallback >= m.n_items)      # a last click on an item outside the catalogue we know
if bad.any():
    fallback[bad] = int(m.st["pop_order"][0])
    ol.write_offers(a.out, users, fallback)
    print(f"stage0: {int(bad.sum())} fallback items outside the known catalogue replaced by the top item", flush=True)
cal = json.load(open(os.path.join(_here, cfg["calib"]))) if cfg.get("calib") else None
hs = vo.histories(req)
rej = {}
if cfg["policy"] == "mask":
    # baked at build time: works with no runtime feedback at all (string user ids: the front translated it)
    bm = os.environ.get("VENUE_BAKED_MASK") or (os.path.join(_here, cfg["baked_mask"]) if cfg.get("baked_mask")
                                                else None)
    if bm and os.path.exists(bm):
        with np.load(bm, allow_pickle=False) as z:
            for u, i in zip(z["user_id"].tolist(), z["item_id"].tolist()):
                rej.setdefault(int(u), set()).add(int(i))
    # plus whatever feedback the harness passes now (union), under the same label rules as the build (never fatal)
    for u, s in vp.rejections(fb, cfg.get("self_label", "self"), bool(cfg.get("own_only"))).items():
        rej.setdefault(u, set()).update(s)
value = np.load(os.path.join(_here, cfg["value"]), allow_pickle=False) if cfg.get("value") else None
print(f"mask: {sum(len(v) for v in rej.values())} rejected (user, item) pairs from {len(rej)} users"
      if cfg["policy"] == "mask" else f"policy {cfg['policy']}", flush=True)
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
    if cfg["policy"] in ("mask", "mnlclone"):
        o = np.argsort(-p, 1, kind="stable")
        cand, p = np.take_along_axis(cand, o, 1), np.take_along_axis(p, o, 1)
        if cfg["policy"] == "mask":
            cand, p = vp.mask_rejected(cand, p, users[idx], rej)
            pick = vp.pick_weighted(cand, p, value)
        else:
            pick = vp.pick_mnl_clone(cand, p, float(cfg.get("clone_p", 1.0)))
    elif cfg["policy"] == "mnl":
        pick = ol.policy_mnl(p, cand, vo.rival_prob(m, h, cand))
    elif cfg["policy"] == "penalty":
        pick = ol.policy(p, cand, vo.rival_prob(m, h, cand), float(cfg["lam"]))
    elif value is not None:
        pick = vp.pick_weighted(cand, p, value)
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
