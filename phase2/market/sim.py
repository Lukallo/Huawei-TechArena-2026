#!/usr/bin/env python3
"""Marketplace v2: one offer per agent per listener-step, four develop/submit/evaluate/release rounds.

FACT (organisers' webinar slides): Phase 2 asks "which item should your agent offer?". Our agent and rival agents each
make ONE offer to the same listener; the simulated user responds to the offers; 4 rounds of develop -> submit ->
evaluate on new data -> release responses -> learn. UNKNOWN: the scoring rule, the number of rivals, the time limit,
the data format. Everything below that goes beyond those facts is OUR ASSUMPTION, chosen to be conservative.

Listener (the Phase 1 generator we reverse-engineered, make_synth.py docstring): tastes u and items v uniform on the
8-dim unit sphere; utility(j) = beta*u.v_j + gamma*1[j in the user's last 20 clicks]; no-choice utility c_u ~
N(c0, sigma^2); the user picks ONE of the distinct offered items or nothing, by MNL (Gumbel-max). Several agents
offering the same item: the item is in the choice set once and the credit is split equally between them.

Common random numbers: every Gumbel draw is a hash of (seed, round, user, item), so two submissions run on the same
round see the same rival offers and the same user noise, and differ only through their own offers (paired control).

Data an agent gets (files, see run_round.py):
  history.parquet   initial data, Phase 1 style, long format: event_id, user_id, item_id, timestamp, clicked
                    (10 items shown per event by a popularity sampler: a click reflects preference AND exposure).
                    A warm-up period before it reaches agents only through request histories, as in Phase 1.
  requests.jsonl    one line per user needing an offer this round: request_id, round, user_id, timestamp,
                    history_item_ids, history_timestamps (the user's last 20 clicks, market choices included).
  feedback.parquet  released responses of earlier rounds. release='own' (default, conservative): only this agent's
                    offers and whether the user chose them. release='all': every agent's offers (labelled) and the
                    item chosen (-1 = none).
Metrics per round and agent: choice share = credit / total choices; click rate = credit / requests; plus the
expected versions (sum of MNL probabilities, lower noise) that we use for policy comparisons.

v3 OPTIONS (all off by default; off = v2 behaviour bit for bit). World options, set at init (`init_market(..., v3=...)`
or `World.generate(..., **world_opts)`); every one is OUR ASSUMPTION about what the webinar's words could mean:
  generation (World.generate kwargs)
    pop_w       0.0   item quality = pop_w * z(logpop) added to utility (history AND market): a popularity-bias world,
                      where the exposure sampler's popularity is also true appeal (v2: popularity is exposure only)
    cold_frac   0.0   share of users with NO warm-up or history clicks (new users); requests then draw exactly
                      `cold_share` (default = cold_frac) of their users from them
    hist_days   7     days of released history (short/long-history worlds); warm_days 7 as in v2
  dynamics (dict `v3`, stored on the world; read by World.respond / World.advance)
    typed       False responses are typed events: a chosen item is a SKIP with p = skip_base * 2 * sigmoid(-skip_slope *
                      u.v) (bad matches get skipped), else a REPLAY if it is in the user's last 20 clicks, else a PLAY.
                      A skip earns no credit and does not enter the click history. Released feedback gets an `event`
                      column (play / replay / skip / none); response = 1 only for play / replay.
    skip_base   0.25, skip_slope 3.0
    new_items   0     items added to the catalogue at the start of every round (random taste vectors, no history);
                      public/catalogue.parquet gets item_id, first_round and is copied next to the agent's history
    new_boost   0.0   utility bonus of an item in the round it enters (novelty appeal); negative = distrust of new items
    drift       0.0   taste drift per round: u <- normalise(u + drift * N(0, I/D))
    fatigue     0.0   utility -= fatigue * (times the item appears in the user's last 20 clicks): repeats wear out
                      (with gamma, the net repeat effect is gamma - fatigue * count)
    session_len 1     each request is a session: the user sees the same offers `session_len` times in a row; after
                      each step the choice enters the history (re-click bonus / fatigue apply at the next step);
                      credit is summed over steps, independent noise per step
All draws of the dynamics (drift, new items, skips) are counter-based or seeded by (seed, round), so paired runs stay
paired: two submissions see the same drift, the same new items, and the same skip coins for the same (user, item).
"""
from __future__ import annotations

import json
import os
import pickle

import numpy as np
import polars as pl

D = 8
HL = 20
DAY = 86400
T0 = 1737331200              # start of the released history (2025-01-20 00:00 UTC)
NONE_ITEM = 1 << 40          # hash key of the no-choice option

FB_SCHEMA = {"round": pl.Int32, "request_id": pl.Utf8, "user_id": pl.Int64, "timestamp": pl.Int64, "agent": pl.Utf8,
             "item_id": pl.Int64, "response": pl.Int8, "propensity": pl.Float64, "tag": pl.Utf8,
             "chosen_item": pl.Int64}


# ------------------------------------------------------------------ counter-based randomness (common random numbers)

def _mix(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def gumbel(seed, rnd, user, item):
    """Standard Gumbel noise that depends only on (seed, round, user, item)."""
    with np.errstate(over="ignore"):
        h = _mix(np.uint64(seed) * np.uint64(1000003) + np.uint64(rnd))
        h = _mix(h ^ np.asarray(user, np.int64).astype(np.uint64))
        h = _mix(h ^ np.asarray(item, np.int64).astype(np.uint64) * np.uint64(0x2545F4914F6CDD1D))
    u = ((h >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / (1 << 53))
    return -np.log(-np.log(u))


def uniform(seed, rnd, user, item, salt):
    """Uniform(0,1) that depends only on (seed, round, user, item, salt): v3 coins (skips)."""
    g = gumbel(np.uint64(seed) ^ np.uint64(salt * 0x51ED27 + 1), rnd, user, item)
    return np.exp(-np.exp(-g))                       # Gumbel CDF of a Gumbel draw = its uniform


V3_DEFAULTS = dict(typed=False, skip_base=0.25, skip_slope=3.0, new_items=0, new_boost=0.0, drift=0.0, fatigue=0.0,
                   session_len=1,
                   # scope extension (9 Nov 13:25): user models, collision rules, more mechanics
                   choice_model="mnl", pos_bonus=0.0, collision="split", offer_fatigue=0.0, crowding=0.0,
                   item_value_sigma=0.0)
CHOICE_MODELS = ("mnl", "hard", "threshold")
COLLISIONS = ("split", "first", "none", "fastest", "full")


# ------------------------------------------------------------------ world

def _values(rng, n, sigma):
    """Item value weights: lognormal(0, sigma) scaled to mean 1 in expectation (exp(-sigma^2/2) factor)."""
    return np.exp(sigma * rng.standard_normal(n) - sigma ** 2 / 2)


def _unit(rng, n):
    x = rng.standard_normal((n, D))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class World:
    """Hidden truth plus the per-user click state (item, ts) that drives the re-click bonus and request histories."""

    def __init__(self, U, V, cu, rate, beta=4.7, gamma=0.3, clicks=None):
        self.U, self.V, self.cu, self.rate = U, V, cu, rate
        self.beta, self.gamma = float(beta), float(gamma)
        self.clicks = clicks if clicks is not None else [[] for _ in range(len(U))]
        self.q = None                  # v3: item quality (pop_w * z(logpop)); None = v2 (no intrinsic appeal)
        self.cold = None               # v3: bool mask of users created without clicks; None = v2
        self.cold_share = 0.0
        self.first_round = None        # v3: round in which each item entered (0 = initial catalogue)
        self.value = None              # v3: per-item value weight of a win (item_value_sigma); None = all 1
        self.offered = None            # v3 offer_fatigue: per user {item: times offered by any agent}
        self.v3 = dict(V3_DEFAULTS)
        self.t_end = T0 + 7 * DAY      # end of the released history = time of round 1 (v3: hist_days)

    n_users = property(lambda s: len(s.U))
    n_items = property(lambda s: len(s.V))

    def opt(self, k):
        """v3 option (worlds pickled by v2 have no v3 dict)."""
        return getattr(self, "v3", V3_DEFAULTS).get(k, V3_DEFAULTS[k])

    @property
    def is_v2(self):
        return getattr(self, "q", None) is None and all(self.opt(k) == v for k, v in V3_DEFAULTS.items())

    @classmethod
    def generate(cls, n_users=2000, n_items=1000, seed=0, beta=4.7, gamma=0.3, c0=2.8, sigma=0.6, rate=1.2,
                 warm_days=7, hist_days=7, pop_w=0.0, cold_frac=0.0, cold_share=None, v3=None):
        """Same generator as make_synth.py (popularity slates of 10, MNL with re-click bonus, Poisson users).
        Returns (world, history DataFrame of the last `hist_days` days). v3 options: module docstring."""
        rng = np.random.default_rng(seed)
        U, V = _unit(rng, n_users), _unit(rng, n_items)
        cu = c0 + sigma * rng.standard_normal(n_users)
        logpop = 0.8 * rng.standard_normal(n_items)
        lam = np.exp(np.log(rate) + 0.9 * rng.standard_normal(n_users))          # events per day
        span = (warm_days + hist_days) * DAY
        t_start = T0 - warm_days * DAY
        n_ev = rng.poisson(lam * span / DAY)
        cold = None
        if cold_frac > 0:                       # separate stream: the v2 draws above are unchanged
            cold = np.zeros(n_users, bool)
            cold[np.random.default_rng([seed, 77]).choice(n_users, int(round(cold_frac * n_users)), replace=False)] = 1
            n_ev = np.where(cold, 0, n_ev)
        q = None
        if pop_w:
            q = pop_w * (logpop - logpop.mean()) / logpop.std()
        e_user = np.repeat(np.arange(n_users), n_ev)
        e_ts = t_start + (rng.random(len(e_user)) * span).astype(np.int64) // 60 * 60
        o = np.lexsort((e_user, e_ts))
        e_user, e_ts = e_user[o], e_ts[o]
        n = len(e_ts)
        g = rng.gumbel(size=(n, n_items)).astype(np.float32) + logpop[None, :].astype(np.float32)
        C = np.argpartition(-g, 10, axis=1)[:, :10]
        del g
        zt = beta * np.einsum("ed,ekd->ek", U[e_user], V[C])
        if q is not None:
            zt = zt + q[C]
        r_draw = rng.random(n)
        w = cls(U, V, cu, lam, beta, gamma)
        w.q, w.cold = q, cold
        w.t_end = T0 + hist_days * DAY
        w.cold_share = float(cold_frac if cold_share is None else cold_share) if cold is not None else 0.0
        w.v3.update(v3 or {})
        bad = set(w.v3) - set(V3_DEFAULTS)
        if bad:
            raise ValueError(f"unknown v3 options {sorted(bad)}")
        if w.opt("new_items"):
            w.first_round = np.zeros(n_items, np.int64)
        if w.opt("choice_model") not in CHOICE_MODELS or w.opt("collision") not in COLLISIONS:
            raise ValueError(f"choice_model in {CHOICE_MODELS}, collision in {COLLISIONS}")
        if w.opt("item_value_sigma"):
            w.value = _values(np.random.default_rng([seed, 88]), n_items, w.opt("item_value_sigma"))
        click = np.full(n, -1, np.int64)
        for e in range(n):
            u = e_user[e]
            last = {i for i, _ in w.clicks[u][-HL:]}
            z = zt[e] + gamma * np.fromiter((c in last for c in C[e]), bool, 10)
            m = max(z.max(), cu[u])
            p = np.exp(z - m)
            p /= p.sum() + np.exp(cu[u] - m)
            cs = np.cumsum(p)
            if r_draw[e] < cs[-1]:
                k = int(np.searchsorted(cs, r_draw[e], side="right"))
                click[e] = k
                w.clicks[u].append((int(C[e, k]), int(e_ts[e])))
        keep = e_ts >= T0
        ev = np.flatnonzero(keep)
        hist = pl.DataFrame({
            "event_id": np.repeat(ev, 10).astype(np.int64), "user_id": np.repeat(e_user[ev], 10).astype(np.int64),
            "item_id": C[ev].ravel().astype(np.int64), "timestamp": np.repeat(e_ts[ev], 10).astype(np.int64),
            "clicked": (click[ev][:, None] == np.arange(10)).ravel().astype(np.int8)})
        return w, hist

    @classmethod
    def from_synth(cls, synth_dir):
        """Use a make_synth.py output folder (train.csv + truth.npz) as the world and its train.csv as the history."""
        tr = np.load(os.path.join(synth_dir, "truth.npz"))
        beta, gamma = float(tr["params"][0]), float(tr["params"][1])
        umap = pl.DataFrame({"user_id": tr["user_id"], "u": np.arange(len(tr["user_id"]), dtype=np.int64)})
        imap = pl.DataFrame({"item_id": tr["item_id"], "i": np.arange(len(tr["item_id"]), dtype=np.int64)})
        df = (pl.read_csv(os.path.join(synth_dir, "train.csv"), infer_schema=False)
              .join(umap, on="user_id").join(imap, on="item_id"))
        ev = df.select("event_id").unique(maintain_order=True).with_row_index("e")
        df = df.join(ev, on="event_id")
        hist = df.select(pl.col("e").cast(pl.Int64).alias("event_id"), pl.col("u").alias("user_id"),
                         pl.col("i").alias("item_id"), pl.col("timestamp").cast(pl.Int64),
                         pl.col("clicked").cast(pl.Int8)).sort(["timestamp", "event_id"])
        w = cls(tr["U"], tr["V"], tr["cu"], np.ones(len(tr["U"])), beta, gamma)
        # click state: each user's last train event carries the warm-up history; add that event's own click
        idx = {s: k for k, s in enumerate(tr["item_id"])}
        # ci = the click inside the user's LAST event only (not the last click over all events: that would re-add an
        # older click with the wrong timestamp)
        last = df.sort(["timestamp", "e"]).group_by("u").agg(
            pl.col("history_item_ids").last(), pl.col("history_timestamps").last(),
            pl.col("i").filter((pl.col("clicked") == "1") & (pl.col("e") == pl.col("e").last())).first().alias("ci"),
            pl.col("timestamp").last())
        n_ev = df.group_by("u").agg(pl.col("e").n_unique().alias("n"))
        w.rate[n_ev["u"].to_numpy()] = n_ev["n"].to_numpy() / 7.0
        for u, hi, ht, ci, ts in last.iter_rows():
            w.clicks[u] = [(idx[s], int(t)) for s, t in zip(json.loads(hi), json.loads(ht))]
            if ci is not None:
                w.clicks[u].append((int(ci), int(ts)))
        return w, hist

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.__dict__, f)

    @classmethod
    def load(cls, path):
        w = cls.__new__(cls)
        with open(path, "rb") as f:
            w.__dict__.update(pickle.load(f))
        return w

    # -------------------------------------------------------------- one market step for a batch of requests

    def choose(self, users, offers, seed, rnd, step=0, extra=None):
        """users (n,), offers (n, A) item ids with -1 = no offer. Returns chosen item (n,) (-1 = none),
        p_item (n, A) MNL probability of each slot's item (0 for invalid / duplicate slots, shared by duplicates)
        and owners (n, A) = number of agents that offered that slot's item. `step` > 0 (v3 sessions) draws fresh
        noise for a later step of the same session."""
        n, A = offers.shape
        valid = offers >= 0
        util = np.full((n, A), -np.inf)
        own = np.zeros((n, A), np.int64)
        first = np.zeros((n, A), bool)
        for a in range(A):
            o = np.where(valid[:, a], offers[:, a], 0)
            util[:, a] = np.where(valid[:, a], self.beta * np.einsum("nd,nd->n", self.U[users], self.V[o]), -np.inf)
            own[:, a] = ((offers == offers[:, [a]]) & valid).sum(1) * valid[:, a]
            first[:, a] = valid[:, a] & ~((offers[:, :a] == offers[:, [a]]) & valid[:, :a]).any(1)
        for r in range(n):
            last = {i for i, _ in self.clicks[users[r]][-HL:]}
            for a in range(A):
                if valid[r, a] and offers[r, a] in last:
                    util[r, a] += self.gamma
        if not self.is_v2:
            util = util + self._v3_util(users, offers, valid, rnd)
        if extra is not None:
            util = util + np.where(valid, extra, 0.0)
        zu = np.where(first, util, -np.inf)
        cm = self.opt("choice_model")
        if cm != "mnl":
            return self._choose_det(users, offers, valid, first, zu, seed, rnd, step, cm)
        c = self.cu[users]
        m = np.maximum(np.max(zu, 1), c)
        ez = np.exp(zu - m[:, None])
        den = ez.sum(1) + np.exp(c - m)
        p_first = ez / den[:, None]
        p_item = np.zeros((n, A))
        for a in range(A):            # a duplicate slot carries the probability of its item (its first occurrence)
            same = (offers == offers[:, [a]]) & first & valid[:, [a]]
            p_item[:, a] = (p_first * same).sum(1)
        key = rnd if step == 0 else rnd * 1000 + step
        g = np.where(first, gumbel(seed, key, users[:, None], np.where(valid, offers, 0)), 0.0)
        tot = np.where(first, zu + g, -np.inf)
        g0 = c + gumbel(seed, key, users, np.full(n, NONE_ITEM))
        best = np.argmax(tot, 1)
        pick = tot[np.arange(n), best] > g0
        chosen = np.where(pick, offers[np.arange(n), best], -1)
        return chosen, p_item, own

    # -------------------------------------------------------------- v3
    def _choose_det(self, users, offers, valid, first, zu, seed, rnd, step, cm):
        """U2 'hard': the single best offer if its (noise-free) utility beats the user's no-choice level c_u, else
        nothing. U3 'threshold': uniform pick among the offers whose utility beats c_u. Ties (U2) and the U3 pick use
        a seeded coin per (seed, round, user, item): no item-id bias."""
        n, A = offers.shape
        key = rnd if step == 0 else rnd * 1000 + step
        coin = np.where(first, uniform(seed, key, users[:, None], np.where(valid, offers, 0), 5), -1.0)
        c = self.cu[users]
        if cm == "hard":
            tot = np.where(first, zu + 1e-9 * coin, -np.inf)
            best = np.argmax(tot, 1)
            ok = zu[np.arange(n), best] > c
            sel = np.zeros((n, A), bool)
            sel[np.arange(n), best] = ok
        else:
            above = first & (zu > c[:, None])
            pick = np.argmax(np.where(above, coin, -2.0), 1)
            ok = above.any(1)
            sel = np.zeros((n, A), bool)
            sel[np.arange(n), pick] = ok
            k = np.maximum(above.sum(1), 1)
        chosen = np.where(ok, offers[np.arange(n), np.argmax(sel, 1)], -1)
        own = np.zeros((n, A), np.int64)
        p_item = np.zeros((n, A))
        for a in range(A):
            own[:, a] = ((offers == offers[:, [a]]) & valid).sum(1) * valid[:, a]
            same = (offers == offers[:, [a]]) & first & valid[:, [a]]
            if cm == "hard":
                p_item[:, a] = (same & sel).any(1)
            else:
                p_item[:, a] = (same & above).any(1) / k
        return chosen, p_item, own

    def listing(self, users, A, seed, rnd):
        """Seeded random listing order of the A offer slots per request: rank (n, A), 0 = listed first."""
        h = uniform(seed, rnd, users[:, None], np.arange(A)[None, :], 7)
        return np.argsort(np.argsort(h, 1), 1)

    def credit_weights(self, offers, own, rank, latency):
        """(n, A) share of the credit a slot gets when its item is chosen. split: 1/owners (v2). first: the slot
        listed first among the item's offerers. fastest: the offerer with the lowest latency (ties: listing order,
        which is seeded random). none: a duplicated item earns nobody anything. full (organisers' Phase 2 rule, 13 Nov):
        every offerer of the chosen item gets its full credit, no split."""
        rule = self.opt("collision")
        valid = offers >= 0
        if rule == "split":
            return valid / np.maximum(own, 1)
        if rule == "full":
            return valid.astype(float)
        if rule == "none":
            return (valid & (own == 1)).astype(float)
        lat = np.zeros(offers.shape[1]) if latency is None else np.asarray(latency, float)
        key = rank.astype(float) if rule == "first" else lat[None, :] * 1e6 + rank
        w = np.zeros(offers.shape)
        for a in range(offers.shape[1]):
            same = (offers == offers[:, [a]]) & valid
            w[:, a] = valid[:, a] & (np.where(same, key, np.inf).min(1) == key[:, a])
        return w

    def _v3_util(self, users, offers, valid, rnd):
        """Extra utility of v3 worlds: item quality, novelty bonus of items entering this round, fatigue."""
        o = np.where(valid, offers, 0)
        x = np.zeros(offers.shape)
        if getattr(self, "q", None) is not None:
            x += self.q[o]
        if self.opt("new_boost") and getattr(self, "first_round", None) is not None:
            x += self.opt("new_boost") * (self.first_round[o] == rnd)
        of = self.opt("offer_fatigue")
        if of and getattr(self, "offered", None):
            for r in range(len(users)):
                cnt = self.offered.get(int(users[r]))
                if cnt:
                    x[r] -= of * np.array([cnt.get(int(i), 0) for i in o[r]])
        f = self.opt("fatigue")
        if f:
            for r in range(len(users)):
                h = [i for i, _ in self.clicks[users[r]][-HL:]]
                if h:
                    cnt = {}
                    for i in h:
                        cnt[i] = cnt.get(i, 0) + 1
                    x[r] -= f * np.array([cnt.get(int(i), 0) for i in o[r]])
        return np.where(valid, x, 0.0)

    def p_skip(self, users, items):
        """v3 typed: probability that a chosen item is skipped (0 when typed is off)."""
        if not self.opt("typed"):
            return np.zeros(np.broadcast(users, items).shape)
        uv = np.einsum("...d,...d->...", self.U[users], self.V[np.maximum(items, 0)])
        return self.opt("skip_base") * 2.0 / (1.0 + np.exp(self.opt("skip_slope") * uv))

    def advance(self, rnd, seed):
        """Start of round `rnd` (v3): taste drift and new items. No-op in v2 worlds. Same draws for every submission."""
        rng = np.random.default_rng([seed, rnd, 55])
        d = self.opt("drift")
        if d:
            U = self.U + d * rng.standard_normal(self.U.shape) / np.sqrt(D)
            self.U = U / np.linalg.norm(U, axis=1, keepdims=True)
        k = int(self.opt("new_items"))
        if k:
            self.V = np.vstack([self.V, _unit(rng, k)])
            if getattr(self, "q", None) is not None:
                self.q = np.concatenate([self.q, (self.q.std() or 1.0) * rng.standard_normal(k)])
            if getattr(self, "value", None) is not None:
                self.value = np.concatenate([self.value, _values(rng, k, self.opt("item_value_sigma"))])
            fr = self.first_round if self.first_round is not None else np.zeros(self.n_items - k, np.int64)
            self.first_round = np.concatenate([fr, np.full(k, rnd, np.int64)])

    def respond(self, users, offers, seed, rnd, ts, latency=None):
        """One market step with the v3 dynamics. Updates the click state (choices that are not skips) and the offer
        counts (offer_fatigue). Returns dict:
          chosen (S, n) item (-1 none), event (S, n) 0 none / 1 play / 2 replay / 3 skip, p_item (S, n, A), own (n, A),
          win (S, n, A) bool = the slot's item was chosen and not skipped, exp_win (S, n, A) = p_item * (1 - p_skip)
          * item value, exp_choices (S, n) expected value of non-skip choices (sum over distinct items),
          choice_value (S, n) value of the realised non-skip choice, weight (n, A) credit share of a slot when its
          item wins (collision rule), rank (n, A) listing order (0 = first), value (S, n, A) win value per slot.
        latency: (A,) seconds per slot's agent for collision='fastest'.
        In a v2 world (S = 1, untyped, mnl, split) chosen / p_item are exactly World.choose's."""
        S = max(1, int(self.opt("session_len")))
        n, A = offers.shape
        valid = offers >= 0
        first = np.zeros((n, A), bool)
        for a in range(A):
            first[:, a] = valid[:, a] & ~((offers[:, :a] == offers[:, [a]]) & valid[:, :a]).any(1)
        ps = self.p_skip(users[:, None], offers) * valid
        rank = self.listing(users, A, seed, rnd)
        extra = None
        pb, cr = self.opt("pos_bonus"), self.opt("crowding")
        if pb or cr:
            extra = np.zeros((n, A))
            if pb:                                     # the item of the first-listed slot gets the bonus
                top = offers[np.arange(n), np.argmin(np.where(valid, rank, A + 1), 1)]
                extra += pb * ((offers == top[:, None]) & (top[:, None] >= 0))
            if cr:                                     # appeal drops with how many offers push the item this round
                cnt = np.bincount(offers[valid], minlength=self.n_items)
                extra -= cr * np.log1p(cnt[np.where(valid, offers, 0)] / 10.0)
        own_all = np.zeros((n, A), np.int64)
        for a in range(A):
            own_all[:, a] = ((offers == offers[:, [a]]) & valid).sum(1) * valid[:, a]
        weight = self.credit_weights(offers, own_all, rank, latency)
        val = self.value[np.where(valid, offers, 0)] if getattr(self, "value", None) is not None else None
        out = {k: [] for k in ("chosen", "event", "p_item", "win", "exp_win", "exp_choices", "choice_value")}
        own = None
        for s in range(S):
            last = [{i for i, _ in self.clicks[u][-HL:]} for u in users]
            chosen, p_item, own = self.choose(users, offers, seed, rnd, s, extra)
            ev = np.where(chosen >= 0, 1, 0)
            if self.opt("typed"):
                ci = np.flatnonzero(chosen >= 0)
                if len(ci):
                    psk = self.p_skip(users[ci], chosen[ci])
                    coin = uniform(seed, rnd * 1000 + s, users[ci], chosen[ci], 3)
                    rep = np.array([chosen[i] in last[i] for i in ci])
                    ev[ci] = np.where(coin < psk, 3, np.where(rep, 2, 1))
            ok = (ev == 1) | (ev == 2)
            win = valid & (offers == chosen[:, None]) & ok[:, None]
            exp_win = p_item * (1.0 - ps)
            cv = ok.astype(float)
            if val is not None:
                exp_win = exp_win * val
                cv = np.where(ok, self.value[np.maximum(chosen, 0)], 0.0)
            out["chosen"].append(chosen)
            out["event"].append(ev)
            out["p_item"].append(p_item)
            out["win"].append(win)
            out["exp_win"].append(exp_win)
            out["exp_choices"].append((exp_win * first).sum(1))
            out["choice_value"].append(cv)
            for i in np.flatnonzero(ok):
                self.clicks[users[i]].append((int(chosen[i]), int(ts[i]) + 60 * s))
        if self.opt("offer_fatigue"):
            if getattr(self, "offered", None) is None:
                self.offered = {}
            for r in range(n):
                d = self.offered.setdefault(int(users[r]), {})
                for i in set(offers[r][valid[r]].tolist()):
                    d[i] = d.get(i, 0) + 1
        res = {k: np.stack(v) for k, v in out.items()}
        res["own"] = own
        res["weight"] = weight
        res["rank"] = rank
        res["value"] = (np.ones((S, n, A)) if val is None else np.broadcast_to(val, (S, n, A)))
        return res


# ------------------------------------------------------------------ helpers shared by the round engine

def write_requests(path, req):
    with open(path, "w") as f:
        for q in req:
            f.write(json.dumps(q) + "\n")


def read_requests(path):
    with open(path) as f:
        return [json.loads(x) for x in f if x.strip()]


def make_requests(world, rnd, n_req, seed, t_round):
    """Users needing an offer in round `rnd`: n_req distinct users drawn by activity, one timestamp each."""
    rng = np.random.default_rng([seed, rnd, 7])
    p = world.rate / world.rate.sum()
    cold = getattr(world, "cold", None)
    if cold is not None and cold.any():         # v3: exactly cold_share of the requests come from cold users
        n = min(n_req, world.n_users)
        nc = min(int(round(getattr(world, "cold_share", 0.0) * n)), int(cold.sum()))
        pc, pw = np.where(cold, p, 0), np.where(cold, 0, p)
        uc = rng.choice(world.n_users, nc, replace=False, p=pc / pc.sum()) if nc else np.zeros(0, np.int64)
        uw = rng.choice(world.n_users, min(n - nc, int((~cold).sum())), replace=False, p=pw / pw.sum())
        users = np.sort(np.concatenate([uc, uw]).astype(np.int64))
    else:
        users = np.sort(rng.choice(world.n_users, min(n_req, world.n_users), replace=False, p=p))
    ts = t_round + (rng.random(len(users)) * DAY).astype(np.int64) // 60 * 60
    out = []
    for k, (u, t) in enumerate(zip(users, ts)):
        h = world.clicks[u][-HL:]
        out.append({"request_id": f"r{rnd}_{k:06d}", "round": rnd, "user_id": int(u), "timestamp": int(t),
                    "history_item_ids": [i for i, _ in h], "history_timestamps": [s for _, s in h]})
    return out


def t_end_of(w):
    """End of the released history = start of round 1. v2 and from_synth worlds: T0 + 7 days. Before 9 Nov ~15:30
    every world used T0 + 7 days, so hist_long requests fell mid-history and hist_short had a 5-day gap (review)."""
    return int(getattr(w, "t_end", T0 + 7 * DAY))


def catalogue_frame(w):
    """Public catalogue of a v3 world: item_id, first_round (new items), value (item_value_sigma; win weight)."""
    d = {"item_id": np.arange(w.n_items, dtype=np.int64),
         "first_round": (w.first_round if getattr(w, "first_round", None) is not None
                         else np.zeros(w.n_items)).astype(np.int64)}
    if getattr(w, "value", None) is not None:
        d["value"] = w.value.astype(np.float64)
    return pl.DataFrame(d)


def fb_schema(typed=False, session=False):
    """Released-feedback schema: v2 columns, plus `event` (v3 typed) and `step` (v3 sessions)."""
    s = dict(FB_SCHEMA)
    if typed:
        s["event"] = pl.Utf8
    if session:
        s["step"] = pl.Int32
    return s


def empty_feedback(typed=False, session=False):
    return pl.DataFrame(schema=fb_schema(typed, session))


EVENTS = np.array(["none", "play", "replay", "skip"])


def market_step(w, req, offers, meta, seed, r, release="own", tag="", latency=None):
    """Simulate round r on world w (in place: v3 drift / new items must already be applied with w.advance) for the
    given offers {agent: (n,) item ids, -1 = none} in a fixed agent order. meta {agent: [(item, propensity, tag)]}.
    Returns (rows {agent: metrics}, log DataFrame, released {agent: feedback DataFrame}). Used by run_round (files)
    and sweep.py (in memory), so both run exactly the same market."""
    agents = list(offers)
    n = len(req)
    users = np.array([q["user_id"] for q in req], np.int64)
    ts = np.array([q["timestamp"] for q in req], np.int64)
    O = np.stack([offers[a] for a in agents], 1)
    lat = None if latency is None else np.array([latency.get(a, 0.0) for a in agents], float)
    R = w.respond(users, O, seed, r, ts, lat)
    S = R["chosen"].shape[0]
    own = R["own"]
    ev = R["event"]
    split = w.opt("collision") == "split"
    n_choice = float(R["choice_value"].sum())
    if getattr(w, "value", None) is None:
        n_choice = int(round(n_choice))
    exp_choices = float(R["exp_choices"].sum())
    rows = {}
    valid = O >= 0
    # cond_share (organisers' Phase 2 score, 13 Nov): mean over rows (and session steps) of P(our item chosen |
    # a click on the pooled slate) = expected credit of the row / expected (non-skip) choices of the row. Expected
    # values, no sampling. A row where no click is possible (deterministic users) counts 0.
    ec = R["exp_choices"]                                           # (S, n)
    for a_idx, a in enumerate(agents):
        div = np.maximum(own[:, a_idx], 1)
        wv = R["win"][:, :, a_idx] * R["value"][:, :, a_idx]
        if split:                                   # v2 arithmetic, bit for bit
            credit = float((wv / div).sum())
            exp_credit = float((R["exp_win"][:, :, a_idx] / div).sum())
        else:
            credit = float((wv * R["weight"][:, a_idx]).sum())
            exp_credit = float((R["exp_win"][:, :, a_idx] * R["weight"][:, a_idx]).sum())
        wslot = (1.0 / div) if split else R["weight"][:, a_idx]
        row_cred = R["exp_win"][:, :, a_idx] * wslot                 # (S, n)
        cond = float(np.where(ec > 1e-12, row_cred / np.maximum(ec, 1e-12), 0.0).mean())
        n_off = int(valid[:, a_idx].sum())
        rows[a] = dict(round=r, agent=a, n_req=n, credit=round(credit, 2), share=round(credit / max(n_choice, 1), 4),
                       click_rate=round(credit / n, 4),
                       exp_share=round(exp_credit / max(exp_choices, 1e-9), 4),
                       exp_click_rate=round(exp_credit / n, 4), choice_rate=round(n_choice / n, 4), tag=tag,
                       cond_share=round(cond, 5),
                       collide=round(float(((own[:, a_idx] >= 2) & valid[:, a_idx]).sum()) / max(n_off, 1), 4))
    typed = bool(w.opt("typed"))
    parts = []
    for s in range(S):
        d = {"round": np.full(n * len(agents), r, np.int32),
             "request_id": [q["request_id"] for q in req] * len(agents),
             "user_id": np.tile(users, len(agents)),
             "timestamp": np.tile(ts + 60 * s, len(agents)).astype(np.int64),
             "agent": np.repeat(agents, n),
             "item_id": O.T.ravel(), "p_item": R["p_item"][s].T.ravel(), "owners": own.T.ravel(),
             "chosen_item": np.tile(R["chosen"][s], len(agents)),
             "propensity": [m[1] for a in agents for m in meta[a]],
             "tag": [m[2] for a in agents for m in meta[a]]}
        if typed:
            d["event"] = np.tile(EVENTS[ev[s]], len(agents))
            d["win"] = R["win"][s].T.ravel()
        if S > 1:
            d["step"] = np.full(n * len(agents), s, np.int32)
            d["win"] = R["win"][s].T.ravel()
        if not split or w.opt("pos_bonus"):          # logged: listing order and the credit share (tie-breaks)
            d["list_pos"] = R["rank"].T.ravel()
            d["credit_w"] = R["weight"].T.ravel()
        parts.append(pl.DataFrame(d, schema_overrides={"propensity": pl.Float64, "tag": pl.Utf8}))
    log = pl.concat(parts)
    base = log.filter(pl.col("item_id") >= 0)
    if "win" in base.columns:
        base = base.with_columns(response=pl.col("win").cast(pl.Int8),
                                 **({"event": pl.when(pl.col("item_id") == pl.col("chosen_item")).then(pl.col("event"))
                                     .otherwise(pl.lit("none"))} if typed else {}))
    else:
        base = base.with_columns(response=(pl.col("item_id") == pl.col("chosen_item")).cast(pl.Int8))
    schema = fb_schema(typed, S > 1)
    released = {}
    for a in agents:
        if release == "all":
            fb = base.with_columns(agent=pl.when(pl.col("agent") == a).then(pl.lit("self")).otherwise(pl.col("agent")),
                                   propensity=pl.when(pl.col("agent") == a).then(pl.col("propensity")),
                                   tag=pl.when(pl.col("agent") == a).then(pl.col("tag")))
        else:
            fb = base.filter(pl.col("agent") == a).with_columns(agent=pl.lit("self"),
                                                               chosen_item=pl.lit(None, pl.Int64))
        released[a] = fb.select(list(schema)).cast(schema)
    return rows, log, released


# ------------------------------------------------------------------ round engine (state lives in a market folder)
#
#   MDIR/public/       history.parquet, catalogue.parquet, dev_requests.jsonl, market.json   (agents may read)
#   MDIR/roundN/       requests.jsonl, feedback_<agent>.parquet (input), offers_<agent>.csv, <agent>.log
#   MDIR/released/<agent>/rN.parquet   what was released to that agent after round N
#   MDIR/results.tsv   one line per (round, agent)
#   MDIR/.hidden/      config.json, world_rN.pkl (state after round N), log_rN.parquet (all offers, p, choices)

import csv  # noqa: E402
import shutil  # noqa: E402
import signal  # noqa: E402
import subprocess
import tempfile  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402

from rivals import RIVALS, Stats  # noqa: E402

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from rehearsal.score import _have, _kill_token  # noqa: E402  (same stray-process killer as the rehearsal)

RES_COLS = ["round", "agent", "kind", "status", "elapsed_s", "n_req", "n_offers", "n_invalid", "credit", "share",
            "click_rate", "exp_share", "exp_click_rate", "choice_rate", "tag", "cond_share"]


def init_market(mdir, seed=0, users=2000, items=1000, n_req=1000, rivals=("popular", "recent", "coclick"),
                release="own", limit_s=60.0, from_synth=None, n_rounds=4, **gen):
    if os.path.exists(os.path.join(mdir, ".hidden")):
        raise SystemExit(f"{mdir} already holds a market")
    for d in ("public", ".hidden", "released"):
        os.makedirs(os.path.join(mdir, d), exist_ok=True)
    if from_synth:
        w, hist = World.from_synth(from_synth)
        w.v3.update(gen.get("v3") or {})
    else:
        w, hist = World.generate(users, items, seed, **gen)
    hist.write_parquet(os.path.join(mdir, "public", "history.parquet"))
    (catalogue_frame(w) if getattr(w, "value", None) is not None else
     pl.DataFrame({"item_id": np.arange(w.n_items, dtype=np.int64)})).write_parquet(
        os.path.join(mdir, "public", "catalogue.parquet"))
    write_requests(os.path.join(mdir, "public", "dev_requests.jsonl"),
                   make_requests(w, 0, min(300, n_req), seed, t_end_of(w)))  # after all history, like round 1
    w.save(os.path.join(mdir, ".hidden", "world_r0.pkl"))
    cfg = dict(seed=seed, n_req=n_req, rivals=list(rivals), release=release, limit_s=limit_s, n_rounds=n_rounds,
               n_users=w.n_users, n_items=w.n_items, beta=w.beta, gamma=w.gamma, from_synth=from_synth,
               t_first_round=t_end_of(w), v3=w.v3, world_opts={k: v for k, v in gen.items() if k != "v3"})
    json.dump(cfg, open(os.path.join(mdir, ".hidden", "config.json"), "w"), indent=1)
    pub = dict(n_rounds=n_rounds, limit_s=limit_s, release=release, n_items=w.n_items, requests_per_round=n_req,
               contract="python agent.py --requests REQ.jsonl --history HIST.parquet --feedback FB.parquet "
                        "--out OFFERS.csv ; OFFERS.csv lines user_id,item_id[,propensity[,tag]]")
    json.dump(pub, open(os.path.join(mdir, "public", "market.json"), "w"), indent=1)
    with open(os.path.join(mdir, "results.tsv"), "w") as f:
        f.write("\t".join(RES_COLS) + "\n")
    return cfg, hist


def run_agent(sub_dir, req, hist, fb, out, limit, cores=0, log=None, extra=()):
    """Run SUB_DIR/agent.py in a fresh process group with a hard limit (SIGKILL at the limit, the conservative
    reading), then kill everything it started, including setsid'd children (rehearsal/score.py logic).
    `extra`: more files copied next to the history (v3: catalogue.parquet when new items enter)."""
    # inputs are copied to a fresh temp dir, so no path handed to the agent points into the market folder (whose
    # .hidden/ holds the truth). Same-user processes could still search for it: honour system, see ROUNDS.md.
    tmp = tempfile.mkdtemp(prefix="agentrun_")
    ins = {}
    for k, src in (("requests", req), ("history", hist), ("feedback", fb)):
        ins[k] = os.path.join(tmp, os.path.basename(src))
        shutil.copy(src, ins[k])
    for src in extra:
        shutil.copy(src, os.path.join(tmp, os.path.basename(src)))
    tmp_out = os.path.join(tmp, "offers.csv")
    cmd = [sys.executable, "agent.py", "--requests", ins["requests"], "--history", ins["history"],
           "--feedback", ins["feedback"], "--out", tmp_out]
    if cores and _have("taskset"):
        cmd = ["taskset", "-c", f"0-{cores - 1}"] + cmd
    token = uuid.uuid4().hex
    env = dict(os.environ, TIME_LIMIT_S=str(limit), REHEARSAL_RUN=token)
    if cores and cores > 0:  # never set an empty N_THREADS: int("") crashes toolkit.gbdt
        from threadcap import cap_env
        env.update(cap_env(cores))      # OMP/MKL/OPENBLAS/polars/rayon caps + no jemalloc background threads
    lf = open(log, "w") if log else subprocess.DEVNULL
    t = time.monotonic()
    status = "ok"
    try:
        p = subprocess.Popen(cmd, cwd=sub_dir, env=env, start_new_session=True, stdout=lf, stderr=subprocess.STDOUT)
    except OSError as e:
        return 0.0, f"spawn_failed:{e.__class__.__name__}"
    try:
        p.wait(timeout=limit)
    except subprocess.TimeoutExpired:
        status = "KILL@limit"
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()
    el = time.monotonic() - t
    if status == "ok" and p.returncode != 0:
        status = f"exit{p.returncode}"
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    n = _kill_token(token)
    if n:
        status += f"+killed{n}stray"
    if log:
        lf.close()
    if os.path.exists(tmp_out):
        shutil.copy(tmp_out, out)
    elif os.path.exists(out):
        os.remove(out)
    shutil.rmtree(tmp, ignore_errors=True)
    return el, status


def parse_offers(path, users, n_items):
    """OFFERS.csv -> {user_id: (item_id, propensity|None, tag|None)}. Only complete lines count (a last line
    without its newline may be cut by the kill). Invalid: unparsable, unknown user, item outside the catalogue,
    second line for a user (the first valid one counts). An optional header line is skipped."""
    got, bad = {}, 0
    if not os.path.exists(path):
        return got, bad
    with open(path, newline="", errors="replace") as f:
        text = f.read()
    if text and not text.endswith("\n"):
        text = text[: text.rfind("\n") + 1]
    for k, row in enumerate(csv.reader(text.splitlines())):
        if not row or (k == 0 and row[0].strip().lower() == "user_id"):
            continue
        try:
            u, i = int(row[0]), int(row[1])
            prop = float(row[2]) if len(row) > 2 and row[2].strip() else None
            if prop is not None and not (0.0 < prop <= 1.0):
                prop = None
            tag = row[3][:64] if len(row) > 3 else None
        except (ValueError, IndexError):
            bad += 1
            continue
        if u not in users or not (0 <= i < n_items) or u in got:
            bad += 1
            continue
        got[u] = (i, prop, tag)
    return got, bad


def _feedback_for(mdir, name, upto, typed=False, session=False):
    parts = [pl.read_parquet(os.path.join(mdir, "released", name, f"r{r}.parquet")) for r in range(1, upto)
             if os.path.exists(os.path.join(mdir, "released", name, f"r{r}.parquet"))]
    return pl.concat(parts) if parts else empty_feedback(typed, session)


def rival_offers(rivals, stats, req, fb_of, seed, r):
    """Offers of the rivals (list of RIVALS names) in round r: {rival_X: (n,) items}. fb_of(name) -> its feedback."""
    out = {}
    for k, pol in enumerate(rivals):
        rn = f"rival_{chr(65 + k)}"
        rng = np.random.default_rng([seed, r, 1000 + k])
        out[rn] = np.array(RIVALS[pol](stats, req, fb_of(rn), rng), np.int64)
    return out


def _clear_round(mdir, r, names):
    shutil.rmtree(os.path.join(mdir, f"round{r}"), ignore_errors=True)
    for f in (f"world_r{r}.pkl", f"log_r{r}.parquet"):
        if os.path.exists(os.path.join(mdir, ".hidden", f)):
            os.remove(os.path.join(mdir, ".hidden", f))
    for n in os.listdir(os.path.join(mdir, "released")):
        p = os.path.join(mdir, "released", n, f"r{r}.parquet")
        if os.path.exists(p):
            os.remove(p)
    with open(os.path.join(mdir, "results.tsv")) as f:
        lines = f.readlines()
    with open(os.path.join(mdir, "results.tsv"), "w") as f:
        f.writelines([lines[0]] + [x for x in lines[1:] if not x.startswith(f"{r}\t")])


def run_round(mdir, r, subs, limit=None, cores=0, retry=False, tag="", verbose=True):
    """Evaluate round r: run every submission (name -> folder) under the limit, compute rival offers, simulate the
    listener, log, release feedback, append results. Returns the result rows."""
    cfg = json.load(open(os.path.join(mdir, ".hidden", "config.json")))
    limit = float(limit or cfg["limit_s"])
    if not 1 <= r <= cfg["n_rounds"]:
        raise SystemExit(f"round must be 1..{cfg['n_rounds']}")
    if not os.path.exists(os.path.join(mdir, ".hidden", f"world_r{r - 1}.pkl")):
        raise SystemExit(f"round {r - 1} has not been run yet")
    if os.path.exists(os.path.join(mdir, ".hidden", f"world_r{r + 1}.pkl")):
        raise SystemExit(f"round {r + 1} already ran; round {r} can no longer be re-run")
    if os.path.exists(os.path.join(mdir, ".hidden", f"world_r{r}.pkl")):
        if not retry:
            raise SystemExit(f"round {r} already ran; pass --retry to replace it (same requests, rivals and noise)")
        _clear_round(mdir, r, subs)
    names = list(subs)
    rival_names = [f"rival_{chr(65 + k)}" for k in range(len(cfg["rivals"]))]
    if set(names) & set(rival_names) or len(set(names)) != len(names) or any(n == "self" for n in names):
        raise SystemExit("submission names must be distinct and not 'self' or rival_*")
    w = World.load(os.path.join(mdir, ".hidden", f"world_r{r - 1}.pkl"))
    seed = cfg["seed"]
    typed, session = bool(w.opt("typed")), w.opt("session_len") > 1
    if not w.is_v2:
        w.advance(r, seed)
    extra = ()
    if w.opt("new_items") or getattr(w, "value", None) is not None:
        cat = os.path.join(mdir, "public", "catalogue.parquet")
        catalogue_frame(w).write_parquet(cat)
        extra = (cat,)
    rd = os.path.join(mdir, f"round{r}")
    os.makedirs(rd, exist_ok=True)
    req = make_requests(w, r, cfg["n_req"], seed, cfg["t_first_round"] + (r - 1) * DAY)
    rq_path = os.path.join(rd, "requests.jsonl")
    write_requests(rq_path, req)
    hist_path = os.path.join(mdir, "public", "history.parquet")
    users = np.array([q["user_id"] for q in req], np.int64)
    uset = set(users.tolist())
    n = len(req)
    offers, meta, rows = {}, {}, {}
    for name in names:
        fb_path = os.path.join(rd, f"feedback_{name}.parquet")
        _feedback_for(mdir, name, r, typed, session).write_parquet(fb_path)
        out = os.path.join(rd, f"offers_{name}.csv")
        el, st = run_agent(subs[name], rq_path, hist_path, fb_path, out, limit, cores, os.path.join(rd, f"{name}.log"),
                           extra)
        got, bad = parse_offers(out, uset, w.n_items)
        if not got:
            st = "NO_VALID_OFFERS:" + st
        offers[name] = np.array([got[u][0] if u in got else -1 for u in users], np.int64)
        meta[name] = [got.get(u, (None, None, None)) for u in users]
        rows[name] = dict(kind="sub", status=st, elapsed_s=round(el, 2), n_offers=len(got), n_invalid=bad)
    stats = Stats(pl.read_parquet(hist_path), w.n_items)
    riv = rival_offers(cfg["rivals"], stats, req, lambda rn: _feedback_for(mdir, rn, r, typed, session), seed, r)
    for k, (rn, pol) in enumerate(zip(rival_names, cfg["rivals"])):
        offers[rn] = riv[rn]
        meta[rn] = [(None, None, None)] * n
        rows[rn] = dict(kind=f"rival:{pol}", status="ok", elapsed_s=0.0, n_offers=n, n_invalid=0)
    agents = names + rival_names
    from rivals import RIVAL_LATENCY
    lat = {a: (rows[a]["elapsed_s"] if rows[a]["kind"] == "sub" else RIVAL_LATENCY.get(rows[a]["kind"][6:], 1.0))
           for a in agents}
    m_rows, log, released = market_step(w, req, {a: offers[a] for a in agents}, meta, seed, r, cfg["release"], tag,
                                        lat)
    res = [dict(m_rows[a], **rows[a]) for a in agents]
    # log everything (hidden), save the updated world, release feedback
    log.write_parquet(os.path.join(mdir, ".hidden", f"log_r{r}.parquet"))
    w.save(os.path.join(mdir, ".hidden", f"world_r{r}.pkl"))
    for a in agents:
        os.makedirs(os.path.join(mdir, "released", a), exist_ok=True)
        released[a].write_parquet(os.path.join(mdir, "released", a, f"r{r}.parquet"))
    with open(os.path.join(mdir, "results.tsv"), "a") as f:
        for row in res:
            f.write("\t".join(str(row[c]) for c in RES_COLS) + "\n")
    if verbose:
        print_results(res)
    return res


def print_results(res):
    cols = ["round", "agent", "kind", "status", "elapsed_s", "n_offers", "n_invalid", "share", "click_rate",
            "exp_share", "exp_click_rate", "choice_rate", "cond_share"]
    print("\t".join(cols))
    for row in res:
        print("\t".join(str(row[c]) for c in cols))


def dry_run(mdir, sub_dir, limit=None, cores=0, name="dry"):
    """Run a submission on public/dev_requests.jsonl with the current (empty) feedback and validate the output.
    Changes no market state."""
    cfg = json.load(open(os.path.join(mdir, ".hidden", "config.json")))
    limit = float(limit or cfg["limit_s"])
    dd = os.path.join(mdir, "dry", name)
    os.makedirs(dd, exist_ok=True)
    req_path = os.path.join(mdir, "public", "dev_requests.jsonl")
    fb_path = os.path.join(dd, "feedback.parquet")
    v3 = cfg.get("v3") or {}
    empty_feedback(bool(v3.get("typed")), int(v3.get("session_len", 1)) > 1).write_parquet(fb_path)
    out = os.path.join(dd, "offers.csv")
    if os.path.exists(out):
        os.remove(out)
    el, st = run_agent(sub_dir, req_path, os.path.join(mdir, "public", "history.parquet"), fb_path, out, limit,
                       cores, os.path.join(dd, "agent.log"))
    req = read_requests(req_path)
    got, bad = parse_offers(out, {q["user_id"] for q in req}, cfg["n_items"])
    if not got:
        st = "NO_VALID_OFFERS:" + st
    print(f"dry run: status {st}  elapsed {el:.1f}s of {limit:.0f}s  valid offers {len(got)}/{len(req)}  "
          f"invalid lines {bad}  log {os.path.join(dd, 'agent.log')}")
    return el, st, len(got), bad
