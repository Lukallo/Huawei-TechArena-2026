#!/usr/bin/env python3
"""#91 rank-inside-lane-A A/B on round 3: fit lane A on round-3 days 0-1, score day-2 clicked 3-item slates.

  python eval_lanea.py WORKTREE DATA_DIR OUT.npz [--rank] [--perm SEED] [--seeds 0,1]

WORKTREE = the branch checkout whose phase2/offer/offer.py + toolkit/gbdt.py are used (base or rank).
--rank: OfferModel(rank_sw=True, extra=("rank",)) (rank branch only); --perm: the permuted-rank control.
Serving-style histories: each user's clicks before the cut, last 50 (solution hist_len). Saves per-slate accuracy,
log-loss, user ids and the raw scores, for the paired comparison (compare_lanea.py).
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import polars as pl

T0 = 1736121600
CUT = T0 + 2 * 86400

ap = argparse.ArgumentParser()
ap.add_argument("worktree"); ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--rank", action="store_true"); ap.add_argument("--perm", type=int, default=None)
ap.add_argument("--seeds", default="0,1")
a = ap.parse_args()
sys.path[:0] = [a.worktree, os.path.join(a.worktree, "phase2", "offer")]
import offer  # noqa: E402

t = time.time()
fb = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(f"{a.data}/feedback_long.part*of4.parquet"))])
items = fb["itemID"].unique().sort(); users = fb["user_id"].unique().sort()
fb = fb.join(pl.DataFrame({"itemID": items, "item_id": np.arange(len(items))}), on="itemID") \
       .join(pl.DataFrame({"user_id": users, "uid": np.arange(len(users))}), on="user_id")
NI, NU = len(items), len(users)
fit = fb.filter(pl.col("timestamp") < CUT).sort(["timestamp", "event_id", "item_id"])
ev = fit.group_by("event_id", maintain_order=True).agg(pl.col("uid").first(), pl.col("timestamp").first())
emap = dict(zip(ev["event_id"].to_list(), range(ev.height)))
ev_user = ev["uid"].to_numpy(); ev_ts = ev["timestamp"].to_numpy()
cl = fit.filter(pl.col("clicked") == 1)
cmap = dict(zip(cl["event_id"].to_list(), cl["item_id"].to_list()))
clk, hi, ht, ptr = {}, [], [], [0]                  # as venue_offer.fit_model: as-of last-20 click histories
for e, u, tt in zip(ev["event_id"].to_list(), ev_user, ev_ts):
    h = clk.get(u, [])[-20:]
    hi += [x[0] for x in h]; ht += [x[1] for x in h]; ptr.append(len(hi))
    if e in cmap:
        clk.setdefault(u, []).append((cmap[e], int(tt)))
rows = offer.Rows(np.array([emap[e] for e in fit["event_id"].to_list()]), fit["item_id"].to_numpy(),
                  fit["clicked"].to_numpy().astype(np.int8), ev_user, ev_ts, np.array(ptr),
                  np.array(hi, np.int64), np.array(ht, np.int64), NU, NI)
print(f"fit rows {len(rows.item):,}, events {len(ev_ts):,}, users {NU:,}, items {NI:,} ({time.time() - t:.0f}s)", flush=True)

# test: day-2 clicked 3-item slates; histories frozen at the cut (serving style), last 50 clicks
te = fb.filter(pl.col("timestamp") >= CUT)
g = te.group_by("event_id").agg(pl.col("uid").first(), pl.col("item_id").sort(), pl.col("clicked").sum().alias("nc"),
                                pl.len().alias("k"))
g = g.filter((pl.col("nc") == 1) & (pl.col("k") == 3)).sort("event_id")
won = te.filter(pl.col("clicked") == 1).select("event_id", pl.col("item_id").alias("won"))
g = g.join(won, on="event_id")
C = np.array(g["item_id"].to_list(), np.int64); U = g["uid"].to_numpy(); W = g["won"].to_numpy()
pos = (C == W[:, None]).argmax(1)
H = {u: [(i, tt, 1) for i, tt in v[-50:]] for u, v in clk.items()}
hs = [H.get(u, []) for u in U]
print(f"test slates {len(C):,}, users {len(np.unique(U)):,}", flush=True)

kw = {}
if a.rank:
    kw = dict(rank_sw=True, extra=("rank",))
if a.perm is not None:
    kw["rank_perm"] = a.perm
LG = []
for sd in [int(s) for s in a.seeds.split(",")]:
    t = time.time()
    m = offer.OfferModel(device="cpu", seed=sd, **kw).fit(rows)
    p = np.clip(np.asarray(m.score(hs, C), float), 1e-6, 1 - 1e-6)
    LG.append(np.log(p / (1 - p)))
    print(f"seed {sd}: fit+score {time.time() - t:.0f}s, regime {m.fit_info.get('regime', '?')[:40]}", flush=True)
L = np.mean(LG, 0)
tie = np.random.default_rng(0).random(L.shape) * 1e-9
acc = ((L + tie).argmax(1) == pos).astype(float)
P = 1 / (1 + np.exp(-L))
ll = -np.log(P[np.arange(len(C)), pos] / P.sum(1))
np.savez(a.out, acc=acc, ll=ll, U=U, L=L, kw=str(kw))
print(f"RESULT {a.out}: kw {kw} accuracy {acc.mean():.4f} log-loss {ll.mean():.4f}")
