"""Stateless round learner (red-team item 3): everything it needs from earlier rounds is REBUILT from the released
feedback file plus this frozen code. It never relies on the venue echoing our propensity/tag columns back.

How: in round r, the arm (offer rule) for user u is a fixed function of a hash of (SALT, r, u) and the arm
probabilities p_r. p_r is itself a deterministic function of the released rows of rounds < r (via `decide`). So
round-(r+1) code recomputes, for every released row of round r, exactly which arm made the offer and with what
propensity: replay(fb) walks rounds 1, 2, ... recomputing p_1 (no data), the arms of round 1, p_2 from round 1's
rows, and so on. Needed columns of the released file: round, user_id, response (and agent='self' rows under
release=all). The propensity and tag columns we write are only used by the test that checks the replay.

Arm values are SNIPS over arm-level propensities (= a per-arm weighted mean of the response). Decision: the arm with
the best value replaces the prior arm only if it beats the prior by more than Z standard errors of the difference
and has >= MIN_N rows. Arms (rules on lane A scores, agents/lanea_lib.py):
  0 best      lane A's best item
  1 second    lane A's 2nd-best item (clone avoidance)
  2 penalty   argmax p * (1 - 0.5 rival_p), offerlib heuristic rival model
  3 recent    the user's last click (else best)
  4 mnlclone  MNL expected credit if a rival offers our best item (keep it or take the 2nd/3rd uncontested)
Items the user rejected or skipped from us before are masked out (if another candidate is left).
"""
from __future__ import annotations

import numpy as np

ARMS = ["best", "second", "penalty", "recent", "mnlclone"]
CFG = dict(prior=0, eps={1: 0.10, 2: 0.10}, z=1.0, min_n=30, salt=20261114, arms=(0, 1, 2, 3, 4))
# Review 9 Nov: with these defaults (eps 0.10 over 5 arms, ~12 rows per non-prior arm per round at 600 requests,
# min_n 30) the learner NEVER switches arms in the sweep: it is laneA_mask + exploration. `arms` restricts the arm
# set (exploration is split over the allowed arms only), so learning can act with fewer, larger arms.


def hash01(salt, rnd, users):
    """Uniform [0,1) from (salt, round, user) with a splitmix64 mix: identical in every round's code and process."""
    with np.errstate(over="ignore"):
        x = np.asarray(users, np.int64).astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
        x = x ^ (np.uint64(salt) * np.uint64(0xD1B54A32D192ED03) + np.uint64(rnd))
        for _ in range(2):
            x = x + np.uint64(0x9E3779B97F4A7C15)
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            x = x ^ (x >> np.uint64(31))
    return (x >> np.uint64(11)).astype(np.float64) * (1.0 / (1 << 53))


def arm_probs(best, eps, k=len(ARMS), arms=None):
    """eps spread evenly over the allowed arms (default all), the rest on `best`."""
    arms = list(range(k)) if arms is None else list(arms)
    p = np.zeros(k)
    p[arms] = eps / len(arms)
    p[best] += 1.0 - eps
    return p


def assign(rnd, users, probs, salt):
    """Arm per user and its propensity, from hash(salt, round, user) and the round's arm probabilities."""
    u = hash01(salt, rnd, users)
    arm = np.minimum(np.searchsorted(np.cumsum(probs), u, side="right"), len(probs) - 1)
    return arm, probs[arm]


def values(arm, prop, y, k=len(ARMS)):
    """SNIPS value, row count and standard error per arm."""
    v, n, se = np.full(k, np.nan), np.zeros(k), np.full(k, np.inf)
    for a in range(k):
        s = arm == a
        if s.any():
            w = 1.0 / prop[s]
            v[a] = (w * y[s]).sum() / w.sum()
            n[a] = s.sum()
            eff = w.sum() ** 2 / (w ** 2).sum()
            se[a] = np.sqrt(max(v[a] * (1 - v[a]), 1e-4) / eff)
    return v, n, se


def per_request(arm, prop, y, rr, users):
    """Session rows (several steps per request) -> one row per (round, user): mean response, so the SE counts
    requests, not steps (review 9 Nov)."""
    if len(y) == 0:
        return arm, prop, y, rr
    key = rr.astype(np.int64) * (1 << 40) + users.astype(np.int64)
    _, first, inv = np.unique(key, return_index=True, return_inverse=True)
    ym = np.bincount(inv, weights=y) / np.bincount(inv)
    return arm[first], prop[first], ym, rr[first]


def decide(arm, prop, y, cfg=CFG, rr=None, probs=None):
    """Best arm from logged rows: the prior unless another arm beats it by > z SE (both with >= min_n rows).
    With rr/probs, only rows from rounds where EVERY allowed arm had positive probability are compared, so all arms
    are judged on the same rounds (review 9 Nov: the prior arm used to get the exploit rounds too)."""
    pr = cfg["prior"]
    allowed = list(cfg.get("arms", range(len(ARMS))))
    if rr is not None and probs is not None and len(y):
        full = np.array([r in probs and (probs[r][allowed] > 0).all() for r in rr])
        arm, prop, y = arm[full], prop[full], y[full]
    if len(y) == 0:
        return pr
    v, n, se = values(arm, prop, y)
    n[[a for a in range(len(ARMS)) if a not in allowed]] = 0
    if n[pr] < cfg["min_n"]:
        return pr
    gain = np.where(n >= cfg["min_n"], (v - v[pr]) - cfg["z"] * np.sqrt(se ** 2 + se[pr] ** 2), -np.inf)
    gain[pr] = -np.inf
    k = int(np.argmax(gain))
    return k if gain[k] > 0 else pr


def own_rows(fb):
    if fb is None or not fb.height:
        return None
    return fb.filter(fb["agent"] == "self") if "agent" in fb.columns else fb


def current_round(fb):
    """1 + the last released round (stateless: does not need the request's round field)."""
    f = own_rows(fb)
    return 1 if f is None or not f.height else int(f["round"].max()) + 1


def replay(fb, cfg=CFG):
    """Rebuild every past round's arm probabilities and every released row's (arm, propensity) from the released
    feedback alone. Returns (arm, prop, y, round) arrays over the own released rows (in file order) and
    {round: probs} including the CURRENT round's probabilities."""
    f = own_rows(fb)
    r_now = current_round(fb)
    probs = {}
    if f is None or not f.height:
        probs[1] = arm_probs(cfg["prior"], cfg["eps"].get(1, 0.0), arms=cfg.get("arms"))
        return np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0, int), probs
    rr = f["round"].to_numpy()
    users = f["user_id"].to_numpy()
    y = f["response"].to_numpy().astype(float)
    arm = np.full(len(rr), -1)
    prop = np.zeros(len(rr))
    for r in range(1, r_now + 1):
        past = rr < r
        a_, p_, y_, r_ = per_request(arm[past], prop[past], y[past], rr[past], users[past])
        best = decide(a_, p_, y_, cfg, r_, probs)
        probs[r] = arm_probs(best, cfg["eps"].get(r, 0.0), arms=cfg.get("arms"))
        s = rr == r
        if s.any():
            arm[s], prop[s] = assign(r, users[s], probs[r], cfg["salt"])
    return arm, prop, y, rr, probs


def arm_picks(m, req, fb):
    """(n_arms, n) item each arm would offer, from a fitted lane A model (lanea_lib)."""
    import lanea_lib as la
    cand, p = la.ranked(m, req, 50)
    f = own_rows(fb)
    if f is not None and f.height:                       # mask items this user rejected / skipped from us before
        rej = f.filter(f["response"] == 0).group_by("user_id").agg("item_id")
        rej = {u: set(i) for u, i in rej.iter_rows()}
        for r, q in enumerate(req):
            s = rej.get(q["user_id"])
            if s:
                bad = np.isin(cand[r], list(s))
                if (~bad & np.isfinite(p[r])).any():
                    p[r] = np.where(bad, -np.inf, p[r])
        o = np.argsort(-p, 1, kind="stable")
        cand, p = np.take_along_axis(cand, o, 1), np.take_along_axis(p, o, 1)
    picks = np.zeros((len(ARMS), len(req)), np.int64)
    picks[0] = la.pick_rank(cand, p, 0)
    picks[1] = la.pick_rank(cand, p, 1)
    picks[2] = la.pick_penalty(cand, p, la.rival_p_heur(m, req, cand), 0.5)
    picks[3] = la.recent_or(req, picks[0])
    picks[4] = la.pick_mnl_clone(cand, p, 1.0)
    return picks


def act(m, req, fb, cfg=CFG):
    """This round's offers: (items, propensity, arm) per request, plus the round's arm probabilities."""
    users = np.array([q["user_id"] for q in req], np.int64)
    r = current_round(fb)
    probs = replay(fb, cfg)[4][r]
    arm, prop = assign(r, users, probs, cfg["salt"])
    picks = arm_picks(m, req, fb)
    return picks[arm, np.arange(len(req))], prop, arm, r, probs
