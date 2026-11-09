"""Offer rules on lane A scores for the venue bundles: a self-contained PORT of the market-v3 sweep code
(phase2/market/agents/lanea_lib.py + agents/stateless/slearn.arm_picks, branch marsellus/market-v3 @ 6b5496a2).
Copied here so a bundle never imports phase2/market at inference. venue/test_parity.py checks it against the
original (>= 99% identical offers on a 4-round market).

  ranked(m, hs, k)                 lane A candidates sorted by p(click) descending (padding -inf last)
  mask_rejected(cand, p, users, fb) items this user rejected or skipped from us before -> -inf (only if another
                                   finite candidate is left), rows re-sorted  [laneA_mask = DEFAULT]
  pick_rank(cand, p, j)            the j-th best item
  pick_mnl_clone(cand, p, c)       keep the best unless a likely clone of us (prob c) makes the uncontested 2nd/3rd
                                   worth more under MNL expected credit                 [laneA_mnlclone = switch]
  pick_weighted(cand, p, value)    maximise value * p (items carrying values)            [laneA_w]
"""
from __future__ import annotations

import numpy as np


def ranked(m, hs, k=50):
    cand = m.candidates(hs, k)
    p = m.score(hs, cand)
    o = np.argsort(-p, 1, kind="stable")
    return np.take_along_axis(cand, o, 1), np.take_along_axis(p, o, 1)


def rejections(fb):
    """{user_id: set(item_id)} of our own released offers with response 0 (rejected, or skipped under typed events:
    a skip comes back as response 0). Works with release='own' and release='all' (rows of agent 'self')."""
    if fb is None or not fb.height:
        return {}
    f = fb.filter(fb["agent"] == "self") if "agent" in fb.columns else fb
    f = f.filter(f["response"] == 0)
    if not f.height:
        return {}
    g = f.group_by("user_id").agg("item_id")
    return {int(u): set(int(x) for x in i) for u, i in g.iter_rows()}


def mask_rejected(cand, p, users, rej):
    """slearn.arm_picks masking: per user, rejected items -> -inf if any other finite candidate stays; re-sort."""
    if not rej:
        return cand, p
    p = p.copy()
    for r, u in enumerate(users):
        s = rej.get(int(u))
        if s:
            bad = np.isin(cand[r], list(s))
            if (~bad & np.isfinite(p[r])).any():
                p[r] = np.where(bad, -np.inf, p[r])
    o = np.argsort(-p, 1, kind="stable")
    return np.take_along_axis(cand, o, 1), np.take_along_axis(p, o, 1)


def pick_rank(cand, p, j):
    """The j-th best item (0 = best); the best one where the j-th is padding."""
    jj = np.where(np.isfinite(p[:, j]), j, 0) if j < p.shape[1] else np.zeros(len(p), int)
    return cand[np.arange(len(cand)), jj]


def policy_mnl(scores, cand, rival_p, block=None):
    """offerlib.policy_mnl (copied): expected credit under MNL against the expected rival set."""
    p = np.clip(np.where(np.isfinite(scores), scores, 0.0), 1e-6, 1 - 1e-6)
    a = p / (1 - p)
    rp = np.zeros_like(p) if rival_p is None else rival_p
    D = 1.0 + (rp * a).sum(1, keepdims=True)
    v = a / (D - rp * a + a) * (1 - rp / 2)
    v = np.where(np.isfinite(scores), v, -np.inf)
    if block is not None:
        v = np.where(block, -np.inf, v)
    return cand[np.arange(len(cand)), np.argmax(v, 1)]


def pick_mnl_clone(cand, p, c=1.0):
    """MNL expected credit if a rival offers OUR best item with probability c (a clone of us)."""
    rp = np.zeros(p.shape)
    rp[:, 0] = c
    return policy_mnl(p, cand, rp)


def pick_weighted(cand, p, value):
    """Maximise value * p. value None = plain best. Items outside the value table count as invalid."""
    if value is None:
        return pick_rank(cand, p, 0)
    w = value[np.clip(cand, 0, len(value) - 1)]
    v = np.where(np.isfinite(p) & (cand >= 0) & (cand < len(value)), p * w, -np.inf)
    return cand[np.arange(len(cand)), np.argmax(v, 1)]
