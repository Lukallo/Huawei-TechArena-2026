"""Rival agents for marketplace v2 (in-process, stochastic, seeded per (seed, round, rival)).

Each rival sees what a submission sees: the initial history, the round's requests (with the user's last 20 clicks)
and its own released feedback. They are deliberately reasonable, not strong:
  popular   offers a high raw-click-count item (click counts are exposure-confounded: no impression correction),
            sampled from the top 10; learns from its own released market clicks.
  recent    re-offers the user's most recent click (p=0.7) or another of the last 5 (exploits the re-click bonus);
            popular fallback for users without clicks.
  coclick   item-item co-click neighbours of the user's last 10 clicks (a cheap collaborative "taste" agent),
            sampled among the top 5 by a softmax; popular fallback.
"""
from __future__ import annotations

import numpy as np
import polars as pl


class Stats:
    """Item click counts and a symmetric co-click matrix (clicks of the same user within 5 positions)."""

    def __init__(self, hist: pl.DataFrame, n_items: int):
        cl = hist.filter(pl.col("clicked") == 1).sort(["user_id", "timestamp"])
        self.n_items = n_items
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


RIVALS = {"popular": popular, "recent": recent, "coclick": coclick}
