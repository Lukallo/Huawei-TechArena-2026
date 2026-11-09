"""Rival agents for marketplace v2 (in-process, stochastic, seeded per (seed, round, rival)).

Each rival sees what a submission sees: the initial history, the round's requests (with the user's last 20 clicks)
and its own released feedback. They are deliberately reasonable, not strong:
  popular   offers a high raw-click-count item (click counts are exposure-confounded: no impression correction),
            sampled from the top 10; learns from its own released market clicks.
  recent    re-offers the user's most recent click (p=0.7) or another of the last 5 (exploits the re-click bonus);
            popular fallback for users without clicks.
  coclick   item-item co-click neighbours of the user's last 10 clicks (a cheap collaborative "taste" agent),
            sampled among the top 5 by a softmax; popular fallback.
v3 additions (H3 = fixed house bots, H2 = other teams with strong models):
  topscore  H3 'top-score' bot: offerlib.Model greedy argmax (deterministic).
  clone0-3  H2 clone teams: lane A's GBDT scorer (phase2/offer) with another seed and feature subset
            (agents/lanea_lib.py CLONES), offering their best item. They collide with OUR lane A best item.
            clone0 is an exact twin of our lane A (worst case: 100% collision with laneA's best item).
  aclone1-2 adaptive clones: retrain every round on the history + their own released responses.
"""
from __future__ import annotations

import numpy as np
import polars as pl


class Stats:
    """Item click counts and a symmetric co-click matrix (clicks of the same user within 5 positions)."""

    def __init__(self, hist: pl.DataFrame, n_items: int):
        cl = hist.filter(pl.col("clicked") == 1).sort(["user_id", "timestamp"])
        self.n_items = n_items
        self.hist = hist
        self.clicks = np.bincount(cl["item_id"].to_numpy(), minlength=n_items).astype(float)
        u, i = cl["user_id"].to_numpy(), cl["item_id"].to_numpy()
        co = np.zeros((n_items, n_items), np.float32)
        for lag in range(1, 6):
            s = u[lag:] == u[:-lag]
            np.add.at(co, (i[lag:][s], i[:-lag][s]), 1.0)
        self.co = co + co.T
        np.fill_diagonal(self.co, 0)


def _sample_top(rng, score, k, temp=1.0, exclude=()):
    score = score.astype(float).copy()
    if len(exclude):
        score[list(exclude)] = -np.inf
    top = np.argpartition(-score, k)[:k]
    z = score[top] / temp
    p = np.exp(z - z.max())
    return int(rng.choice(top, p=p / p.sum()))


def popular(stats, req, fb, rng):
    cnt = stats.clicks.copy()
    if fb is not None and fb.height:
        won = fb.filter((pl.col("agent") == "self") & (pl.col("response") == 1))["item_id"].to_numpy()
        np.add.at(cnt, won, 1.0)
    logc = np.log1p(cnt)
    return [_sample_top(rng, logc, 10, temp=0.3) for _ in req]


def recent(stats, req, fb, rng):
    logc = np.log1p(stats.clicks)
    out = []
    for q in req:
        h = list(dict.fromkeys(reversed(q["history_item_ids"])))     # most recent first, distinct
        if not h:
            out.append(_sample_top(rng, logc, 10, temp=0.3))
        elif rng.random() < 0.7 or len(h) == 1:
            out.append(int(h[0]))
        else:
            out.append(int(rng.choice(h[1:5])))
    return out


def coclick(stats, req, fb, rng):
    logc = np.log1p(stats.clicks)
    out = []
    for q in req:
        h = q["history_item_ids"][-10:]
        if not h:
            out.append(_sample_top(rng, logc, 10, temp=0.3))
            continue
        w = 1.0 / (1.0 + np.arange(len(h)))[::-1]                     # newest click weighs most
        s = (w[:, None] * stats.co[h]).sum(0)
        s = s / (1.0 + 0.5 * np.sqrt(stats.clicks))                    # damp pure popularity a little
        if s.max() <= 0:
            out.append(_sample_top(rng, logc, 10, temp=0.3))
        else:
            out.append(_sample_top(rng, np.log(s + 1e-9), 5, temp=0.5))
    return out


# ------------------------------------------------------------------ v3 rivals (H3 house bots, H2 clone teams)
# Fitted models are cached per history (the history file is the same in every round of a market), so a 4-round
# market fits each rival model once per process.

_CACHE = {}


def _key(stats, what):
    h = stats.hist
    return (what, h.height, int(h["timestamp"].sum()), int(h["item_id"].sum()), stats.n_items)


def topscore(stats, req, fb, rng):
    """H3 'top-score' house bot: offerlib.Model (exposure-corrected CTR + co-click + re-click logit) greedy argmax,
    deterministic, no rival awareness. Refits per round (the model also reads the request histories)."""
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agents"))
    import offerlib as ol
    m = ol.Model(stats.hist, req, stats.n_items, None)
    hists = [np.array(q["history_item_ids"], np.int64) for q in req]
    cand = m.candidates(hists, 100)
    return ol.policy(m.score(hists, cand), cand, None, 0.0).tolist()


def _clone(k):
    def f(stats, req, fb, rng):
        """H2 clone team k: lane A's GBDT offer scorer with another seed and feature subset (lanea_lib.CLONES),
        offering its best item (a strong team that does not model rivals)."""
        import os, sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agents"))
        import lanea_lib as la
        key = _key(stats, f"clone{k}")
        if key not in _CACHE:
            _CACHE[key] = la.fit_clone(stats.hist, stats.n_items, k)
        cand, p = la.ranked(_CACHE[key], req, 50)
        return la.pick_rank(cand, p, 0).tolist()
    f.__name__ = f"clone{k}"
    return f


def _aclone(k):
    def f(stats, req, fb, rng):
        """Adaptive H2 clone team k: like clone k, but RETRAINS every round on the history plus its own released
        responses (each released offer becomes a 1-item slate event: clicked = response), so it learns from the market
        as "teams update their models between rounds"."""
        import os, sys
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "agents"))
        import lanea_lib as la
        h = stats.hist
        own = fb.filter(pl.col("agent") == "self") if fb is not None and fb.height else None
        if own is not None and own.height:
            e0 = int(h["event_id"].max()) + 1
            add = own.select(pl.lit(0).alias("event_id"), "user_id", "item_id", "timestamp",
                             pl.col("response").alias("clicked")).with_columns(
                event_id=pl.int_range(e0, e0 + own.height, dtype=pl.Int64))
            h = pl.concat([h, add.cast(h.schema)])
        key = _key(stats, f"aclone{k}") + (0 if own is None else own.height,)
        if key not in _CACHE:
            _CACHE[key] = la.fit_clone(h, stats.n_items, k)
        cand, p = la.ranked(_CACHE[key], req, 50)
        return la.pick_rank(cand, p, 0).tolist()
    f.__name__ = f"aclone{k}"
    return f


# nominal answer time (s) of each rival, for collision='fastest' (submissions use their measured time)
RIVAL_LATENCY = {"popular": 0.1, "recent": 0.1, "coclick": 0.3, "topscore": 1.0, "clone0": 2.0, "clone1": 2.0,
                 "clone2": 2.0, "clone3": 2.0, "aclone1": 2.5, "aclone2": 2.5}

RIVALS = {"popular": popular, "recent": recent, "coclick": coclick, "topscore": topscore,
          "clone0": _clone(0), "clone1": _clone(1), "clone2": _clone(2), "clone3": _clone(3),
          "aclone1": _aclone(1), "aclone2": _aclone(2)}
