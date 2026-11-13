"""Lane A (phase2/offer GBDT offer scorer) as a library for the market: fit from HIST.parquet, rank candidates, and
the offer rules the sweep compares (best, k-th best, rival penalty, MNL against a clone of ourselves).

Used by agents/laneA/agent.py, agents/stateless/agent.py, rivals.py (clone rivals = lane A with another seed and
feature subset) and sweep.py. Imports phase2/offer from the repo: set TK_REPO if this file is copied elsewhere.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import polars as pl

_HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("TK_REPO", os.path.abspath(os.path.join(_HERE, "..", "..", "..")))
for _p in (REPO, os.path.join(REPO, "phase2", "offer"), _HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import offer  # noqa: E402
import offerlib as ol  # noqa: E402

# clone variants for H2 rivals: (seed, dropped features, svd dim). Each is "another team with a strong lane-A-like
# model": same family, different seed, a different feature subset.
CLONES = {
    0: dict(seed=0, drop=(), dim=12),            # exact twin of our lane A (a team running the same public recipe)
    1: dict(seed=1, drop=(), dim=12),
    2: dict(seed=2, drop=("cooc_sum", "cooc_norm", "aff_rank"), dim=16),
    3: dict(seed=3, drop=("item_clk_share", "item_imp_share", "item_ctr", "clicks_ago"), dim=10),
}


def rows_from_hist(hist: pl.DataFrame, n_items: int, n_users: int):
    """HIST.parquet (event_id, user_id, item_id, timestamp, clicked) -> offer.Rows with as-of click histories rebuilt
    from the history's own clicks (warm-up clicks are not visible here). Same code as the v2 laneA agent."""
    hist = hist.sort(["timestamp", "event_id", "item_id"])
    ev = hist.group_by("event_id", maintain_order=True).agg(pl.col("user_id").first(), pl.col("timestamp").first())
    emap = {e: k for k, e in enumerate(ev["event_id"].to_list())}
    ev_user = ev["user_id"].to_numpy()
    ev_ts = ev["timestamp"].to_numpy()
    clk = {}
    cl = hist.filter(pl.col("clicked") == 1)
    cmap = dict(zip(cl["event_id"].to_list(), cl["item_id"].to_list()))
    hi, ht, ptr = [], [], [0]
    for e, u, t in zip(ev["event_id"].to_list(), ev_user, ev_ts):
        h = clk.get(u, [])[-20:]
        hi += [x[0] for x in h]
        ht += [x[1] for x in h]
        ptr.append(len(hi))
        if e in cmap:
            clk.setdefault(u, []).append((cmap[e], int(t)))
    return offer.Rows(np.array([emap[e] for e in hist["event_id"].to_list()]), hist["item_id"].to_numpy(),
                      hist["clicked"].to_numpy().astype(np.int8), ev_user, ev_ts, np.array(ptr),
                      np.array(hi, np.int64), np.array(ht, np.int64), int(max(ev_user.max() + 1, n_users)), n_items)


def fit(hist, n_items, n_users=0, seed=0, drop=(), dim=12, **model_kw):
    """Fit lane A on the history. Short histories: OfferModel trains its GBDT on the last 3 days and fits item
    vectors on the clicks BEFORE that window, so a history of <= 3 days crashes in svds (zero matrix; found by the
    sweep's hist_short world, 9 Nov). The windows shrink to train = span/2, early-stop = train/3 when the span is
    < 6 days; for >= 6 days nothing changes (3 / 1 days, as in v2)."""
    span = (int(hist["timestamp"].max()) - int(hist["timestamp"].min())) / 86400.0
    kw = {} if span >= 6.0 else dict(train_days=span / 2, val_days=span / 6)
    m = offer.OfferModel(dim=dim, seed=seed, **kw, **model_kw)
    if drop:
        m.features = [f for f in m.features if f not in set(drop)]
    return m.fit(rows_from_hist(hist, n_items, n_users))


def fit_clone(hist, n_items, k):
    return fit(hist, n_items, **CLONES[k])


def interface_hists(req):
    return [[(i, t, 1) for i, t in zip(q["history_item_ids"], q["history_timestamps"])] for q in req]


def ranked(m, req, k=50):
    """(cand, p) with each row sorted by p descending (padding -inf last)."""
    hs = interface_hists(req)
    cand = m.candidates(hs, k)
    p = m.score(hs, cand)
    o = np.argsort(-p, 1, kind="stable")
    return np.take_along_axis(cand, o, 1), np.take_along_axis(p, o, 1)


def pick_rank(cand, p, j):
    """The j-th best item (0 = best); the best one where the j-th is padding."""
    jj = np.where(np.isfinite(p[:, j]), j, 0) if j < p.shape[1] else np.zeros(len(p), int)
    return cand[np.arange(len(cand)), jj]


def rival_p_heur(m, req, cand):
    """offerlib's heuristic rival model (last click 0.6, another of the last 5 0.15, top-10 by clicks 0.25, co-click
    neighbour of the last 3 clicks 0.15) on lane A's own statistics."""
    pop10 = m.st["pop_order"][:10]
    nb = m.st["nb"]
    r = np.array([ol.HEUR[k] for k in ol.HEUR])
    out = np.zeros(cand.shape)
    for i, q in enumerate(req):
        h = np.array([x for x in q["history_item_ids"] if 0 <= x < m.n_items], np.int64)
        c = cand[i]
        C = np.zeros((len(c), 4), bool)
        if len(h):
            C[:, 0] = c == h[-1]
            C[:, 1] = np.isin(c, h[-5:]) & ~C[:, 0]
            C[:, 3] = np.isin(c, nb[h[-3:], :5].ravel())
        C[:, 2] = np.isin(c, pop10)
        out[i] = 1.0 - np.prod(np.where(C, 1.0 - r[None, :], 1.0), 1)
    return out


def pick_penalty(cand, p, rp, lam):
    return ol.policy(p, cand, rp, lam)


def pick_mnl_clone(cand, p, c=1.0):
    """MNL expected credit if a rival offers OUR best item with probability c (a clone of us): keep the best item
    and split it, or take the 2nd/3rd item uncontested, whichever has the larger expected credit."""
    rp = np.zeros(p.shape)
    rp[:, 0] = c
    return ol.policy_mnl(p, cand, rp)


def pick_mnl_full(m, req, cand, p):
    """Full-credit MNL (organisers' rule, 13 Nov: every offerer of the chosen item gets full credit; score = P(ours |
    a click)). With a_j = p_j / (1 - p_j) and D = sum_k rival_p_k a_k (expected rival attraction; the no-click mass is
    excluded), offering j is worth about a_j / (D - rival_p_j a_j + a_j): joining a rival's item adds nothing to the
    denominator and costs nothing. Rival model: offerlib's heuristic (rival_p_heur). EXPLORATORY (sweep grid F)."""
    pp = np.clip(np.where(np.isfinite(p), p, 0.0), 1e-6, 1 - 1e-6)
    a = pp / (1 - pp)
    rp = rival_p_heur(m, req, cand)
    D = 1e-3 + (rp * a).sum(1, keepdims=True)
    v = np.where(np.isfinite(p), a / (D - rp * a + a), -np.inf)
    return cand[np.arange(len(cand)), np.argmax(v, 1)]


def pick_level1(m, req, cand, p):
    """Level-1 'offer where rivals won't move': assume the level-0 rivals offer our best item (a clone), the user's
    last click (a re-offer bot) and the most clicked item (a popularity bot), each for sure; best-respond with MNL
    expected credit (offerlib.policy_mnl: join a rival item at half credit, or take an uncontested one)."""
    rp = np.zeros(p.shape)
    rp[:, 0] = 1.0
    top = int(m.st["pop_order"][0])
    for i, q in enumerate(req):
        if q["history_item_ids"]:
            rp[i] = np.maximum(rp[i], cand[i] == q["history_item_ids"][-1])
        rp[i] = np.maximum(rp[i], cand[i] == top)
    return ol.policy_mnl(p, cand, rp)


def pick_future(req, cand, p, fv):
    """Feedback-loop aware: an accepted NEW item (not in the user's last 20 clicks) enters the history and becomes a
    re-offer candidate with the re-click bonus in later rounds; re-offering a known item adds no new option.
    value = p * (1 + fv * 1[item not in history]). fv = 0 is myopic lane A."""
    novel = np.array([~np.isin(c, q["history_item_ids"]) for c, q in zip(cand, req)])
    v = np.where(np.isfinite(p), p * (1.0 + fv * novel), -np.inf)
    return cand[np.arange(len(cand)), np.argmax(v, 1)]


def pick_weighted(cand, p, value):
    """Per-item value weights (catalogue `value`): maximise value * p. value None = plain best."""
    if value is None:
        return pick_rank(cand, p, 0)
    w = value[np.clip(cand, 0, len(value) - 1)]
    v = np.where(np.isfinite(p) & (cand >= 0) & (cand < len(value)), p * w, -np.inf)
    return cand[np.arange(len(cand)), np.argmax(v, 1)]


def pick_recent_first(req, cand, p, m):
    """'Recent-first': offer the user's best recent item (the one lane A scores highest among the last 3 distinct
    clicks) unless lane A's top item beats it by a RELATIVE margin m: p_top > (1 + m) * p_recent. Users without
    history, or whose recent items lane A cannot score, get lane A's top item. m = inf is re-offer-recent;
    m = 0 is lane A with ties resolved toward the recent item."""
    out = cand[:, 0].copy()
    for i, q in enumerate(req):
        rec = list(dict.fromkeys(reversed(q["history_item_ids"])))[:3]
        if not rec:
            continue
        s = np.isin(cand[i], rec) & np.isfinite(p[i])
        if not s.any():
            continue
        j = int(np.argmax(np.where(s, p[i], -np.inf)))
        if not p[i, 0] > (1.0 + m) * p[i, j]:
            out[i] = cand[i, j]
    return out


def recent_or(req, fallback):
    return np.array([q["history_item_ids"][-1] if q["history_item_ids"] else f for q, f in zip(req, fallback)],
                    np.int64)
