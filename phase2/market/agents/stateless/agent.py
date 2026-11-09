#!/usr/bin/env python3
"""Stateless round learner on lane A scores (slearn.py): arms + hashed assignment, everything rebuilt from the
released feedback file. Anytime: recent-or-popular first, then the lane A model. Set TK_REPO if copied outside the
repo (imports phase2/offer and phase2/market/agents). Knobs (config.json next to this file, optional):
{"eps": {"1": 0.1, "2": 0.1}, "z": 1.0, "prior": 0}. FREEZE the knobs before round 1: the replay in later rounds
must run the same code and knobs as the round that made the offers."""
import json
import os
import sys
import time

import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("TK_REPO", os.path.abspath(os.path.join(_here, "..", "..", "..", "..")))
sys.path[:0] = [_here, REPO + "/phase2/market/agents", REPO + "/phase2/offer", REPO]
import offerlib as ol  # noqa: E402
import lanea_lib as la  # noqa: E402
import slearn  # noqa: E402

t0 = time.time()
cfg = dict(slearn.CFG)
cp = os.path.join(_here, "config.json")
if os.path.exists(cp):
    c = json.load(open(cp))
    cfg.update({k: v for k, v in c.items() if k != "eps"})
    if "eps" in c:
        cfg["eps"] = {int(k): float(v) for k, v in c["eps"].items()}
a = ol.parse_args()
req, hist, fb = ol.load(a)
users = [q["user_id"] for q in req]
ol.write_offers(a.out, users, ol.recent_or_popular(req, hist))
m = la.fit(hist, ol.n_items_of(a, hist, req), n_users=max(users) + 1 if users else 0)
items, prop, arm, r, probs = slearn.act(m, req, fb, cfg)
ol.write_offers(a.out, users, items, prop, arm)
print(f"stateless: round {r} arm probs {np.round(probs, 3)} arm counts {np.bincount(arm, minlength=len(slearn.ARMS))} "
      f"{time.time() - t0:.1f}s", flush=True)
