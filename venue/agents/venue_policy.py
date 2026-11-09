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


ACCEPT_EVENTS = {"play", "replay", "click", "clicked", "accept", "accepted", "chosen", "choose", "pick", "picked",
                 "like", "liked", "1", "true", "yes"}
REJECT_EVENTS = {"skip", "skipped", "none", "reject", "rejected", "ignore", "ignored", "not_chosen", "no_choice",
                 "dislike", "0", "false", "no"}
MAP_USAGE = ("--map takes comma-separated entries: SRC=CANON renames a column (canonical: agent, user_id, item_id, "
             "response, event), e.g. --map team=agent,uid=user_id; event:WORD=accept|reject classifies an event "
             "value, e.g. --map event:fav=accept,event:pass=reject")


class FeedbackError(ValueError):
    pass


def parse_map(spec):
    """'a=agent,event:fav=accept' -> ({'a': 'agent'}, {'fav': 'accept'})."""
    cols, events = {}, {}
    for part in [x.strip() for x in (spec or "").split(",") if x.strip()]:
        if "=" not in part:
            raise FeedbackError(f"bad --map entry {part!r}. {MAP_USAGE}")
        k, v = [x.strip() for x in part.split("=", 1)]
        if k.startswith("event:"):
            if v not in ("accept", "reject"):
                raise FeedbackError(f"--map {part!r}: an event word maps to accept or reject. {MAP_USAGE}")
            events[k[len("event:"):].lower()] = v
        else:
            cols[k] = v
    return cols, events


def own_rejections(fb, self_label="self", own_only=False, colmap=None, eventmap=None):
    """Our rejected / skipped (user, item) pairs from a released-feedback table, refusing every ambiguous case.
    Returns ({user_id: set(item_id)}, info). Raises FeedbackError with the fix when:
      - there is an agent column but no row carries `self_label` (we would mask nothing; labels found are listed);
      - there is no agent column and own_only is False (rivals' unpicked offers would be masked as ours);
      - own_only is given but the agent column holds several labels (the file is NOT only our rows);
      - a response / event value is neither accept nor reject (listed, with --map usage).
    The response is a numeric/bool response column (0 = rejected or skipped), else event words."""
    import polars as pl
    info = {"rows": 0, "own_rows": 0, "label": self_label, "pairs": 0, "users": 0}
    if fb is None or not fb.height:
        return {}, info
    if colmap:
        fb = fb.rename({k: v for k, v in colmap.items() if k in fb.columns})
    for c in ("user_id", "item_id"):
        if c not in fb.columns:
            raise FeedbackError(f"feedback has no {c!r} column (columns: {fb.columns}). {MAP_USAGE}")
    info["rows"] = fb.height
    if "agent" in fb.columns:
        labels = fb["agent"].cast(pl.Utf8).value_counts(sort=True)
        lab = {str(a): int(n) for a, n in labels.iter_rows()}
        info["labels"] = lab
        if own_only and len(lab) > 1:
            raise FeedbackError(f"--own-only, but the agent column holds {len(lab)} labels {lab}: this file is not "
                                f"only our rows. Pass --self LABEL instead.")
        if not own_only:
            f = fb.filter(fb["agent"].cast(pl.Utf8) == str(self_label))
            if not f.height:
                raise FeedbackError(f"no row has agent == {self_label!r}; labels in the file: {lab}. "
                                    f"Pass --self LABEL with OUR label.")
            fb = f
    elif not own_only:
        raise FeedbackError(f"feedback has no agent column (columns: {fb.columns}), so our rows cannot be told from "
                            f"rivals'. If this file holds ONLY our offers, pass --own-only; if the agent column has "
                            f"another name, --map NAME=agent.")
    info["own_rows"] = fb.height
    resp = None
    if "response" in fb.columns and (fb["response"].dtype == pl.Boolean or fb["response"].dtype.is_numeric()):
        r = fb["response"].cast(pl.Float64)
        bad = sorted(set(r.drop_nulls().unique().to_list()) - {0.0, 1.0})
        if bad:
            raise FeedbackError(f"response values other than 0/1: {bad[:10]}. {MAP_USAGE}")
        resp = (r == 0).fill_null(False)
    else:
        col = "event" if "event" in fb.columns else ("response" if "response" in fb.columns else None)
        if col is None:
            raise FeedbackError(f"feedback has neither a numeric response nor an event column (columns: "
                                f"{fb.columns}). {MAP_USAGE}")
        words = fb[col].cast(pl.Utf8).str.strip_chars().str.to_lowercase()
        em = dict(eventmap or {})
        known = {w: "accept" for w in ACCEPT_EVENTS} | {w: "reject" for w in REJECT_EVENTS} | em
        unknown = sorted(set(words.drop_nulls().unique().to_list()) - set(known))
        if unknown:
            raise FeedbackError(f"unknown {col} values {unknown[:20]} in our rows: classify them, e.g. "
                                f"--map " + ",".join(f"event:{u}=reject" for u in unknown[:3]) + f". {MAP_USAGE}")
        resp = words.replace_strict(known, default=None) == "reject"
        resp = resp.fill_null(False)
    f = fb.filter(resp).select("user_id", "item_id").drop_nulls()
    info["null_rows_dropped"] = int(fb.filter(resp).height - f.height)

    def as_id(s):                     # ints stay ints (whole floats too); anything else keeps its string form
        if s.dtype.is_integer() or (s.dtype.is_float() and bool(((s % 1) == 0).all())):
            return s.cast(pl.Int64)
        return s.cast(pl.Utf8)
    f = f.with_columns(as_id(f["user_id"]), as_id(f["item_id"]))
    if f["item_id"].dtype.is_integer():
        f = f.filter(pl.col("item_id") >= 0)
    info["string_ids"] = not (f["user_id"].dtype.is_integer() and f["item_id"].dtype.is_integer())
    rej = {}
    for u, i in f.iter_rows():
        rej.setdefault(u, set()).add(i)
    info.update(pairs=sum(len(s) for s in rej.values()), users=len(rej))
    return rej, info


def rejections(fb, self_label="self", own_only=False):
    """Runtime (agent) use: the same rules, but never fails the run: an unusable file is ignored with a note."""
    try:
        return own_rejections(fb, self_label, own_only)[0]
    except FeedbackError as e:
        print(f"runtime feedback ignored: {e}", flush=True)
        return {}
    except Exception as e:  # noqa: BLE001
        print(f"runtime feedback ignored ({type(e).__name__}: {e})", flush=True)
        return {}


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
