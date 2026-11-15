"""Shared code for our offer agents (phase2/market/agents/*/agent.py). Implements the INTERFACE.md signatures.

An agent folder must run standalone at the venue: copy this file next to agent.py (`cp agents/offerlib.py SUB/`);
agent.py looks in its own folder first, then in the parent folder.

Pieces:
  load(args)                   requests (list of dicts), history (polars), feedback (polars)
  Model(hist, req, fb)         exposure-corrected item CTR + item-item co-click affinity + re-click flag, combined by a
                               conditional logit fitted on the history slates (time split, the no-click option has
                               its own utility). Schnabel et al. 2016: a logged click reflects preference AND exposure;
                               clicks / impressions per item is the IPS estimate under the logged popularity exposure.
  Model.candidates/score       INTERFACE candidates(histories, k) / score(histories, cand) (lane A can replace score)
  rival_prob(...)              P(some rival offers item j to this user): heuristic, or estimated from release='all'
  policy(scores, cand, rival_p, lam)   INTERFACE policy: argmax score * (1 - lam * rival_p)
  write_offers(path, ...)      atomic write (tmp + rename), so a SIGKILL never leaves a half-written better file
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import polars as pl

HL = 20


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", required=True)
    ap.add_argument("--history", required=True)
    ap.add_argument("--feedback", required=True)
    ap.add_argument("--out", required=True)
    return ap.parse_args()


def load(args):
    with open(args.requests) as f:
        req = [json.loads(x) for x in f if x.strip()]
    hist = pl.read_parquet(args.history)
    fb = pl.read_parquet(args.feedback) if os.path.exists(args.feedback) else None
    return req, hist, fb


def write_offers(path, users, items, prop=None, tags=None):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        f.write("user_id,item_id" + (",propensity,tag" if prop is not None else "") + "\n")
        for k, (u, i) in enumerate(zip(users, items)):
            if i is None or i < 0:
                continue
            if prop is not None:
                f.write(f"{int(u)},{int(i)},{prop[k]:.6g},{tags[k]}\n")
            else:
                f.write(f"{int(u)},{int(i)}\n")
    os.replace(tmp, path)


def recent_or_popular(req, hist):
    """Baseline (a): the user's most recent click, else the item with most raw clicks."""
    top = int(hist.filter(pl.col("clicked") == 1)["item_id"].value_counts(sort=True)["item_id"][0])
    return [int(q["history_item_ids"][-1]) if q["history_item_ids"] else top for q in req]


def n_items_of(args, hist, req):
    """Catalogue size: catalogue.parquet next to the history file if present, else the largest id seen + 1."""
    cat = os.path.join(os.path.dirname(os.path.abspath(args.history)), "catalogue.parquet")
    if os.path.exists(cat):
        return int(pl.read_parquet(cat)["item_id"].max()) + 1
    m = int(hist["item_id"].max())
    for q in req:
        if q["history_item_ids"]:
            m = max(m, max(q["history_item_ids"]))
    return m + 1


class Model:
    def __init__(self, hist: pl.DataFrame, req: list, n_items: int, fb: pl.DataFrame | None = None):
        self.n_items = n_items
        cl = hist.filter(pl.col("clicked") == 1)
        clicks = np.bincount(cl["item_id"].to_numpy(), minlength=n_items).astype(float)
        impr = np.bincount(hist["item_id"].to_numpy(), minlength=n_items).astype(float)
        self.raw_clicks = clicks
        # click sets per user: history clicks + request histories (these also reveal pre-history warm-up clicks)
        pairs = [cl.select("user_id", "item_id", "timestamp")]
        rq = [(q["user_id"], i, t) for q in req for i, t in zip(q["history_item_ids"], q["history_timestamps"])]
        if rq:
            pairs.append(pl.DataFrame(rq, schema={"user_id": pl.Int64, "item_id": pl.Int64, "timestamp": pl.Int64},
                                      orient="row"))
        if fb is not None and fb.height and fb["chosen_item"].is_not_null().any():
            ch = fb.filter(pl.col("chosen_item") >= 0).select("user_id", pl.col("chosen_item").alias("item_id"),
                                                              "timestamp").unique()
            pairs.append(ch)
        allc = pl.concat([p.cast({"user_id": pl.Int64, "item_id": pl.Int64, "timestamp": pl.Int64}) for p in pairs]) \
            .unique().sort(["user_id", "timestamp"])
        self.user_clicks = {u: (g["item_id"].to_numpy(), g["timestamp"].to_numpy())
                            for (u,), g in allc.group_by(["user_id"])}
        # time split for fitting the combination weights: features from data before t_split, labels after
        ts = hist["timestamp"].to_numpy()
        t_split = np.quantile(ts, 0.7)
        before = hist.filter(pl.col("timestamp") < t_split)
        S_fit, ctr_fit = self._item_stats(before, allc.filter(pl.col("timestamp") < t_split), n_items)
        self.w = self._fit(hist.filter(pl.col("timestamp") >= t_split), allc, S_fit, ctr_fit, t_split)
        self.S, self.ctr = self._item_stats(hist, allc, n_items)
        self.clicks, self.impr = clicks, impr

    @staticmethod
    def _item_stats(h, allc, n_items):
        clicks = np.bincount(h.filter(pl.col("clicked") == 1)["item_id"].to_numpy(), minlength=n_items)
        impr = np.bincount(h["item_id"].to_numpy(), minlength=n_items)
        prior = clicks.sum() / max(impr.sum(), 1)
        ctr = (clicks + 5 * prior) / (impr + 5)                     # exposure-corrected, shrunk to the mean
        uid = allc["user_id"].to_numpy()
        _, uix = np.unique(uid, return_inverse=True)
        X = np.zeros((uix.max() + 1 if len(uix) else 1, n_items), np.float32)
        X[uix, allc["item_id"].to_numpy()] = 1.0
        deg = X.sum(0)
        Xn = X / np.sqrt(np.maximum(deg, 1))[None, :]
        S = Xn.T @ Xn
        np.fill_diagonal(S, 0.0)
        return S, np.log(ctr / (1 - ctr))

    def _hist_before(self, u, t):
        it, ts = self.user_clicks.get(u, (np.zeros(0, np.int64), np.zeros(0, np.int64)))
        return it[ts < t][-HL:]

    def features(self, hists, items):
        """hists: list of item arrays (last clicks, oldest first); items (n, k). -> (n, k, 3) features."""
        n, k = items.shape
        F = np.zeros((n, k, 3))
        for r, h in enumerate(hists):
            it = items[r]
            if len(h):
                wts = 0.8 ** np.arange(len(h))[::-1]
                F[r, :, 0] = (wts[:, None] * self.S[h][:, it]).sum(0) / wts.sum()
                F[r, :, 1] = np.isin(it, h)
        F[:, :, 2] = self.ctr[items]
        return F

    def _fit(self, h_after, allc, S, ctr, t_split):
        """Conditional logit over each slate + a no-click option; Newton steps on 3 weights + no-click utility."""
        S0, c0 = getattr(self, "S", None), getattr(self, "ctr", None)
        self.S, self.ctr = S, ctr
        ev = h_after.sort(["event_id", "item_id"]).group_by("event_id", maintain_order=True).agg(
            "user_id", "item_id", "clicked", pl.col("timestamp").first())
        ev = ev.filter(pl.col("item_id").list.len() == 10).head(20000)
        items = np.array(ev["item_id"].to_list())
        y = np.array(ev["clicked"].to_list(), float)
        hists = [self._hist_before(u[0], t_split) for u in ev["user_id"].to_list()]
        F = self.features(hists, items)
        mu, sd = F.reshape(-1, 3).mean(0), F.reshape(-1, 3).std(0) + 1e-9
        self.mu, self.sd = mu, sd
        X = (F - mu) / sd
        n = len(X)
        Xa = np.concatenate([np.concatenate([X, np.zeros((n, 10, 1))], 2),
                             np.concatenate([np.zeros((n, 1, 3)), np.ones((n, 1, 1))], 2)], 1)   # (n, 11, 4)
        ya = np.concatenate([y, (y.sum(1) == 0)[:, None].astype(float)], 1)
        def loglik(w):
            z = Xa @ w
            z = z - z.max(1, keepdims=True)
            return float((ya * (z - np.log(np.exp(z).sum(1, keepdims=True)))).sum() - 0.5e-3 * w @ w)

        # Newton with step halving. Plain Newton diverged (weights ~1e6, every user offered the same 2-4 items) in
        # low-click / weak-taste worlds: found by the v3 sweep in c0_hi and beta_lo, 9 Nov. Where a full step already
        # improves the likelihood, the iterates are unchanged.
        w = np.zeros(4)
        ll = loglik(w)
        for _ in range(25):
            z = Xa @ w
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            ex = (p[:, :, None] * Xa).sum(1)
            g = ((ya - p)[:, :, None] * Xa).sum((0, 1)) - 1e-3 * w
            H = -(np.einsum("nk,nki,nkj->ij", p, Xa, Xa) - ex.T @ ex) - 1e-3 * np.eye(4)
            step = np.linalg.solve(H, g)
            t = 1.0
            while t > 1e-4:
                ll_new = loglik(w - t * step)
                if np.isfinite(ll_new) and ll_new >= ll - 1e-9:
                    break
                t *= 0.5
            if t <= 1e-4:
                break
            w = w - t * step
            ll = ll_new
            if np.abs(t * step).max() < 1e-6:
                break
        self.S, self.ctr = S0, c0
        return w

    # ---------------------------------------------------------------- INTERFACE
    def utilities(self, hists, cand):
        F = (self.features(hists, cand) - self.mu) / self.sd
        return F @ self.w[:3]                                         # MNL utility relative to the slate

    def score(self, hists, cand):
        """p(click) if the item were offered alone (vs the fitted no-click utility); -inf on padding."""
        u = self.utilities(hists, np.where(cand >= 0, cand, 0))
        p = 1.0 / (1.0 + np.exp(-(u - self.w[3])))
        return np.where(cand >= 0, p, -np.inf)

    @staticmethod
    def from_interface(histories):
        """INTERFACE History lists [(item_id, timestamp, response), ...] -> click item arrays (oldest first)."""
        return [np.array([i for i, _, r in sorted(h, key=lambda x: x[1]) if r == 1][-HL:], np.int64)
                for h in histories]

    def candidates(self, hists, k):
        allc = np.tile(np.arange(self.n_items), (len(hists), 1))
        if k >= self.n_items:
            return allc
        u = self.utilities(hists, allc)
        return np.argsort(-u, 1)[:, :k]


def policy(scores, cand, rival_p=None, lam=0.5, block=None):
    """INTERFACE policy: per user the candidate maximising score * (1 - lam * rival_p) (expected credit when a
    rival offering the same item halves it, lam=0.5). `block` (n, k) bool masks candidates out."""
    v = scores.copy()
    if rival_p is not None:
        v = v * np.clip(1.0 - lam * rival_p, 0.0, None)
    if block is not None:
        v = np.where(block, -np.inf, v)
    return cand[np.arange(len(cand)), np.argmax(v, 1)]


def policy_mnl(scores, cand, rival_p, block=None):
    """Expected-credit policy under MNL with the expected rival set. With a_j = p_j / (1 - p_j) (attraction relative
    to no choice, from score = p(click | offered alone)) and D = 1 + sum_k rival_p_k a_k (no choice + expected rival
    attraction), offering j earns about a_j / (D - rival_p_j a_j + a_j) * (1 - rival_p_j / 2): joining a strong rival
    item pays half of a big probability, a different item has to beat the rivals' items."""
    p = np.clip(np.where(np.isfinite(scores), scores, 0.0), 1e-6, 1 - 1e-6)
    a = p / (1 - p)
    rp = np.zeros_like(p) if rival_p is None else rival_p
    D = 1.0 + (rp * a).sum(1, keepdims=True)
    v = a / (D - rp * a + a) * (1 - rp / 2)
    v = np.where(np.isfinite(scores), v, -np.inf)
    if block is not None:
        v = np.where(block, -np.inf, v)
    return cand[np.arange(len(cand)), np.argmax(v, 1)]


# ---------------------------------------------------------------- rival model

HEUR = {"last": 0.6, "recent5": 0.15, "pop10": 0.25, "co5": 0.15}


def _categories(h, cand, pop10, S):
    """(k, 4) bool: cand is the last click / another of the last 5 / a top-10 raw-click item / a top-5 co-click
    neighbour of the last 3 clicks."""
    k = len(cand)
    C = np.zeros((k, 4), bool)
    if len(h):
        C[:, 0] = cand == h[-1]
        C[:, 1] = np.isin(cand, h[-5:]) & ~C[:, 0]
        nb = np.argsort(-S[h[-3:]].sum(0))[:5]
        C[:, 3] = np.isin(cand, nb)
    C[:, 2] = np.isin(cand, pop10)
    return C


def rival_rates(model, fb):
    """Per-category probability that some rival offers a given item of that category. From release='all'
    feedback when present (agent labels other than 'self'), else the HEUR prior."""
    rates = dict(HEUR)
    if fb is None or not fb.height or (fb["agent"] != "self").sum() == 0:
        return rates, "heuristic"
    pop10 = np.argsort(-model.raw_clicks)[:10]
    riv = fb.filter(pl.col("agent") != "self").group_by("request_id").agg("user_id", "timestamp", "item_id")
    num, den = np.zeros(4), np.zeros(4)
    for _, us, ts, its in riv.head(3000).iter_rows():
        h = model._hist_before(us[0], ts[0])
        offered = np.unique(its)
        cats = list(set(h[-5:].tolist()) | set(pop10.tolist()))
        if len(h):
            cats += np.argsort(-model.S[h[-3:]].sum(0))[:5].tolist()
        cand = np.unique(np.array(cats + offered.tolist(), np.int64))
        C = _categories(h, cand, pop10, model.S)
        hit = np.isin(cand, offered)
        num += (C & hit[:, None]).sum(0)
        den += C.sum(0)
    for j, key in enumerate(HEUR):
        if den[j] >= 20:
            rates[key] = float(num[j] / den[j])
    return rates, "estimated"


def rival_prob(model, hists, cand, rates):
    pop10 = np.argsort(-model.raw_clicks)[:10]
    r = np.array([rates[k] for k in HEUR])
    out = np.zeros(cand.shape)
    for i, h in enumerate(hists):
        C = _categories(h, cand[i], pop10, model.S)
        out[i] = 1.0 - np.prod(np.where(C, 1.0 - r[None, :], 1.0), 1)
    return out
