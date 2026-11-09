#!/usr/bin/env python3
"""Competition-aware (b): score every catalogue item with offerlib.Model (exposure-corrected CTR + co-click taste +
re-click flag, conditional-logit weights), then penalise items rivals are likely to offer:
mode "penalty": value = p(click) * (1 - LAM * rival_p); mode "mnl" (default): expected credit under MNL against the
expected rival set (offerlib.policy_mnl). rival_p comes from heuristics, or from release='all' feedback when present.
Knobs: config.json next to this file ({"lam": 0.5, "mode": "mnl"}) or env OFFER_LAM / OFFER_MODE.
Anytime: writes the baseline first, then replaces it atomically."""
import json
import os
import sys
import time

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import offerlib as ol  # noqa: E402

t0 = time.time()
cfg = {"lam": 0.5, "mode": "mnl"}
if os.path.exists(os.path.join(_here, "config.json")):
    cfg.update(json.load(open(os.path.join(_here, "config.json"))))
lam = float(os.environ.get("OFFER_LAM", cfg["lam"]))
mode = os.environ.get("OFFER_MODE", cfg["mode"])
a = ol.parse_args()
req, hist, fb = ol.load(a)
users = [q["user_id"] for q in req]
ol.write_offers(a.out, users, ol.recent_or_popular(req, hist))          # safe answer first (SIGKILL-proof)
m = ol.Model(hist, req, ol.n_items_of(a, hist, req), fb)
hists = [np.array(q["history_item_ids"], np.int64) for q in req]
cand = m.candidates(hists, 100)
sc = m.score(hists, cand)
rates, src = ol.rival_rates(m, fb)
rp = ol.rival_prob(m, hists, cand, rates)
items = ol.policy_mnl(sc, cand, rp) if mode == "mnl" else ol.policy(sc, cand, rp, lam)
ol.write_offers(a.out, users, items)
print(f"compete: mode {mode} lam {lam} weights {np.round(m.w, 3)} rival rates ({src}) "
      f"{ {k: round(v, 3) for k, v in rates.items()} } {time.time() - t0:.1f}s")
