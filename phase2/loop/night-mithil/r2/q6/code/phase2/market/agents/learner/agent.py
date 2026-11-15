#!/usr/bin/env python3
"""Round-to-round learner (c): a bandit over offer rules ("arms"), learnt from our own released responses with IPS.

Arms (each a deterministic rule on offerlib.Model scores):
  0 greedy  lam=0      1 compete lam=0.5      2 avoid lam=1.5      3 recent (last click, else greedy)
  4 fresh   best item NOT in the user's last 20 clicks, lam=0.5       5 mnl  offerlib.policy_mnl (expected credit)
Rounds 1-2: epsilon-greedy (eps 0.3) around the prior arm (compete); rounds 3+: the arm with the best self-normalised
IPS value (SNIPS) minus one standard error, among arms with >= 30 effective samples, else the prior. The reward is
"the user chose our offer" (a split credit is not observable with release='own'). Every offer is logged
with its item-level propensity (sum of the probabilities of the arms that pick that item) and a tag = bitmask of
those arms, so a past offer counts for every arm that would have made it (low-variance IPS). Items a user rejected
from us before are blocked for that user (only if another candidate exists)."""
import os
import sys
import time

import numpy as np
import polars as pl

_here = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [_here, os.path.dirname(_here)]
import offerlib as ol  # noqa: E402

ARMS = ["greedy", "compete", "avoid", "recent", "fresh", "mnl"]
PRIOR, EPS, MIN_EFF = 1, 0.3, 30.0

t0 = time.time()
a = ol.parse_args()
req, hist, fb = ol.load(a)
users = np.array([q["user_id"] for q in req], np.int64)
rnd = int(req[0].get("round", 1)) if req else 1
ol.write_offers(a.out, users, ol.recent_or_popular(req, hist))
m = ol.Model(hist, req, ol.n_items_of(a, hist, req), fb)
hists = [np.array(q["history_item_ids"], np.int64) for q in req]
cand = m.candidates(hists, 100)
sc = m.score(hists, cand)
rates, src = ol.rival_rates(m, fb)
rp = ol.rival_prob(m, hists, cand, rates)
# block items this user already rejected from us
block = np.zeros(cand.shape, bool)
own = fb.filter(pl.col("agent") == "self") if fb is not None and fb.height else None
if own is not None and own.height:
    rej = own.filter(pl.col("response") == 0).group_by("user_id").agg("item_id")
    rej = {u: set(i) for u, i in rej.iter_rows()}
    for r, u in enumerate(users):
        if u in rej:
            block[r] = np.isin(cand[r], list(rej[u]))
    block[block.all(1)] = False
pick = np.zeros((len(ARMS), len(users)), np.int64)
pick[0] = ol.policy(sc, cand, None, 0.0, block)
pick[1] = ol.policy(sc, cand, rp, 0.5, block)
pick[2] = ol.policy(sc, cand, rp, 1.5, block)
pick[3] = [h[-1] if len(h) else g for h, g in zip(hists, pick[0])]
inh = np.array([np.isin(cand[r], hists[r]) for r in range(len(users))])
fresh_block = block | inh
fresh_block[fresh_block.all(1)] = False
pick[4] = ol.policy(sc, cand, rp, 0.5, fresh_block)
pick[5] = ol.policy_mnl(sc, cand, rp, block)

# arm values from logged rounds (SNIPS over item-level propensities)
values, eff = np.full(len(ARMS), np.nan), np.zeros(len(ARMS))
if own is not None and own.height and own["tag"].is_not_null().any():
    lg = own.filter(pl.col("tag").is_not_null() & pl.col("propensity").is_not_null())
    mask = np.array([int(t) for t in lg["tag"].to_list()])
    wt = 1.0 / lg["propensity"].to_numpy()
    y = lg["response"].to_numpy().astype(float)
    for k in range(len(ARMS)):
        s = ((mask >> k) & 1).astype(bool)
        if s.any():
            values[k] = (wt[s] * y[s]).sum() / wt[s].sum()
            eff[k] = wt[s].sum() ** 2 / (wt[s] ** 2).sum()
ok = eff >= MIN_EFF
lcb = values - np.sqrt(np.clip(values * (1 - values), 1e-4, None) / np.maximum(eff, 1))     # value - 1 SE
best = int(np.nanargmax(np.where(ok, lcb, np.nan))) if ok.any() else PRIOR
eps = EPS if rnd <= 2 else 0.0
p_arm = np.full(len(ARMS), eps / len(ARMS))
p_arm[best if rnd > 2 else PRIOR] += 1.0 - eps
rng = np.random.default_rng([rnd, 20261114])
arm = rng.choice(len(ARMS), len(users), p=p_arm)
items = pick[arm, np.arange(len(users))]
same = pick == items[None, :]                                   # which arms would have made this offer
prop = (same * p_arm[:, None]).sum(0)
tags = (same * (1 << np.arange(len(ARMS)))[:, None]).sum(0)
ol.write_offers(a.out, users, items, prop, tags)
print(f"learner: round {rnd} eps {eps} arm values {np.round(values, 4)} eff {np.round(eff)} -> "
      f"{ARMS[best if rnd > 2 else PRIOR]}; rival rates {src}; {time.time() - t0:.1f}s")
