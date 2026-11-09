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


# ------------------------------------------------------------------ world

def _unit(rng, n):
    x = rng.standard_normal((n, D))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class World:
    """Hidden truth plus the per-user click state (item, ts) that drives the re-click bonus and request histories."""

    def __init__(self, U, V, cu, rate, beta=4.7, gamma=0.3, clicks=None):
        self.U, self.V, self.cu, self.rate = U, V, cu, rate
        self.beta, self.gamma = float(beta), float(gamma)
        self.clicks = clicks if clicks is not None else [[] for _ in range(len(U))]

    n_users = property(lambda s: len(s.U))
    n_items = property(lambda s: len(s.V))

    @classmethod
    def generate(cls, n_users=2000, n_items=1000, seed=0, beta=4.7, gamma=0.3, c0=2.8, sigma=0.6, rate=1.2,
                 warm_days=7, hist_days=7):
        """Same generator as make_synth.py (popularity slates of 10, MNL with re-click bonus, Poisson users).
        Returns (world, history DataFrame of the last `hist_days` days)."""
        rng = np.random.default_rng(seed)
        U, V = _unit(rng, n_users), _unit(rng, n_items)
        cu = c0 + sigma * rng.standard_normal(n_users)
        logpop = 0.8 * rng.standard_normal(n_items)
        lam = np.exp(np.log(rate) + 0.9 * rng.standard_normal(n_users))          # events per day
        span = (warm_days + hist_days) * DAY
        t_start = T0 - warm_days * DAY
        n_ev = rng.poisson(lam * span / DAY)
        e_user = np.repeat(np.arange(n_users), n_ev)
        e_ts = t_start + (rng.random(len(e_user)) * span).astype(np.int64) // 60 * 60
        o = np.lexsort((e_user, e_ts))
        e_user, e_ts = e_user[o], e_ts[o]
        n = len(e_ts)
        g = rng.gumbel(size=(n, n_items)).astype(np.float32) + logpop[None, :].astype(np.float32)
        C = np.argpartition(-g, 10, axis=1)[:, :10]
        del g
        zt = beta * np.einsum("ed,ekd->ek", U[e_user], V[C])
        r_draw = rng.random(n)
        w = cls(U, V, cu, lam, beta, gamma)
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

    def choose(self, users, offers, seed, rnd):
        """users (n,), offers (n, A) item ids with -1 = no offer. Returns chosen item (n,) (-1 = none),
        p_item (n, A) MNL probability of each slot's item (0 for invalid / duplicate slots, shared by duplicates)
        and owners (n, A) = number of agents that offered that slot's item."""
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
        zu = np.where(first, util, -np.inf)
        c = self.cu[users]
        m = np.maximum(np.max(zu, 1), c)
        ez = np.exp(zu - m[:, None])
        den = ez.sum(1) + np.exp(c - m)
        p_first = ez / den[:, None]
        p_item = np.zeros((n, A))
        for a in range(A):            # a duplicate slot carries the probability of its item (its first occurrence)
            same = (offers == offers[:, [a]]) & first & valid[:, [a]]
            p_item[:, a] = (p_first * same).sum(1)
        g = np.where(first, gumbel(seed, rnd, users[:, None], np.where(valid, offers, 0)), 0.0)
        tot = np.where(first, zu + g, -np.inf)
        g0 = c + gumbel(seed, rnd, users, np.full(n, NONE_ITEM))
        best = np.argmax(tot, 1)
        pick = tot[np.arange(n), best] > g0
        chosen = np.where(pick, offers[np.arange(n), best], -1)
        return chosen, p_item, own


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
    users = np.sort(rng.choice(world.n_users, min(n_req, world.n_users), replace=False, p=p))
    ts = t_round + (rng.random(len(users)) * DAY).astype(np.int64) // 60 * 60
    out = []
    for k, (u, t) in enumerate(zip(users, ts)):
        h = world.clicks[u][-HL:]
        out.append({"request_id": f"r{rnd}_{k:06d}", "round": rnd, "user_id": int(u), "timestamp": int(t),
                    "history_item_ids": [i for i, _ in h], "history_timestamps": [s for _, s in h]})
    return out


def empty_feedback():
    return pl.DataFrame(schema=FB_SCHEMA)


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
            "click_rate", "exp_share", "exp_click_rate", "choice_rate", "tag"]


def init_market(mdir, seed=0, users=2000, items=1000, n_req=1000, rivals=("popular", "recent", "coclick"),
                release="own", limit_s=60.0, from_synth=None, n_rounds=4, **gen):
    if os.path.exists(os.path.join(mdir, ".hidden")):
        raise SystemExit(f"{mdir} already holds a market")
    for d in ("public", ".hidden", "released"):
        os.makedirs(os.path.join(mdir, d), exist_ok=True)
    w, hist = World.from_synth(from_synth) if from_synth else World.generate(users, items, seed, **gen)
    hist.write_parquet(os.path.join(mdir, "public", "history.parquet"))
    pl.DataFrame({"item_id": np.arange(w.n_items, dtype=np.int64)}).write_parquet(
        os.path.join(mdir, "public", "catalogue.parquet"))
    write_requests(os.path.join(mdir, "public", "dev_requests.jsonl"),
                   make_requests(w, 0, min(300, n_req), seed, T0 + 7 * DAY))  # after all history, like round 1
    w.save(os.path.join(mdir, ".hidden", "world_r0.pkl"))
    cfg = dict(seed=seed, n_req=n_req, rivals=list(rivals), release=release, limit_s=limit_s, n_rounds=n_rounds,
               n_users=w.n_users, n_items=w.n_items, beta=w.beta, gamma=w.gamma, from_synth=from_synth,
               t_first_round=T0 + 7 * DAY)
    json.dump(cfg, open(os.path.join(mdir, ".hidden", "config.json"), "w"), indent=1)
    pub = dict(n_rounds=n_rounds, limit_s=limit_s, release=release, n_items=w.n_items, requests_per_round=n_req,
               contract="python agent.py --requests REQ.jsonl --history HIST.parquet --feedback FB.parquet "
                        "--out OFFERS.csv ; OFFERS.csv lines user_id,item_id[,propensity[,tag]]")
    json.dump(pub, open(os.path.join(mdir, "public", "market.json"), "w"), indent=1)
    with open(os.path.join(mdir, "results.tsv"), "w") as f:
        f.write("\t".join(RES_COLS) + "\n")
    return cfg, hist


def run_agent(sub_dir, req, hist, fb, out, limit, cores=0, log=None):
    """Run SUB_DIR/agent.py in a fresh process group with a hard limit (SIGKILL at the limit, the conservative
    reading), then kill everything it started, including setsid'd children (rehearsal/score.py logic)."""
    # inputs are copied to a fresh temp dir, so no path handed to the agent points into the market folder (whose
    # .hidden/ holds the truth). Same-user processes could still search for it: honour system, see ROUNDS.md.
    tmp = tempfile.mkdtemp(prefix="agentrun_")
    ins = {}
    for k, src in (("requests", req), ("history", hist), ("feedback", fb)):
        ins[k] = os.path.join(tmp, os.path.basename(src))
        shutil.copy(src, ins[k])
    tmp_out = os.path.join(tmp, "offers.csv")
    cmd = [sys.executable, "agent.py", "--requests", ins["requests"], "--history", ins["history"],
           "--feedback", ins["feedback"], "--out", tmp_out]
    if cores and _have("taskset"):
        cmd = ["taskset", "-c", f"0-{cores - 1}"] + cmd
    token = uuid.uuid4().hex
    env = dict(os.environ, TIME_LIMIT_S=str(limit), REHEARSAL_RUN=token)
    if cores and cores > 0:  # never set an empty N_THREADS: int("") crashes toolkit.gbdt
        env.update(OMP_NUM_THREADS=str(cores), N_THREADS=str(cores))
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


def _feedback_for(mdir, name, upto):
    parts = [pl.read_parquet(os.path.join(mdir, "released", name, f"r{r}.parquet")) for r in range(1, upto)
             if os.path.exists(os.path.join(mdir, "released", name, f"r{r}.parquet"))]
    return pl.concat(parts) if parts else empty_feedback()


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
        _feedback_for(mdir, name, r).write_parquet(fb_path)
        out = os.path.join(rd, f"offers_{name}.csv")
        el, st = run_agent(subs[name], rq_path, hist_path, fb_path, out, limit, cores, os.path.join(rd, f"{name}.log"))
        got, bad = parse_offers(out, uset, w.n_items)
        if not got:
            st = "NO_VALID_OFFERS:" + st
        offers[name] = np.array([got[u][0] if u in got else -1 for u in users], np.int64)
        meta[name] = [got.get(u, (None, None, None)) for u in users]
        rows[name] = dict(kind="sub", status=st, elapsed_s=round(el, 2), n_offers=len(got), n_invalid=bad)
    stats = Stats(pl.read_parquet(hist_path), w.n_items)
    for k, (rn, pol) in enumerate(zip(rival_names, cfg["rivals"])):
        rng = np.random.default_rng([seed, r, 1000 + k])
        offers[rn] = np.array(RIVALS[pol](stats, req, _feedback_for(mdir, rn, r), rng), np.int64)
        meta[rn] = [(None, None, None)] * n
        rows[rn] = dict(kind=f"rival:{pol}", status="ok", elapsed_s=0.0, n_offers=n, n_invalid=0)
    agents = names + rival_names
    O = np.stack([offers[a] for a in agents], 1)
    chosen, p_item, own = w.choose(users, O, seed, r)
    n_choice = int((chosen >= 0).sum())
    res = []
    for a_idx, a in enumerate(agents):
        hit = (O[:, a_idx] >= 0) & (chosen == O[:, a_idx])
        credit = float((hit / np.maximum(own[:, a_idx], 1)).sum())
        exp_credit = float((p_item[:, a_idx] / np.maximum(own[:, a_idx], 1)).sum())
        exp_choices = float(sum(p_item[i][[j for j in range(len(agents)) if O[i, j] >= 0 and
                                           O[i, j] not in O[i, :j]]].sum() for i in range(n)))
        row = dict(round=r, agent=a, n_req=n, credit=round(credit, 2),
                   share=round(credit / max(n_choice, 1), 4), click_rate=round(credit / n, 4),
                   exp_share=round(exp_credit / max(exp_choices, 1e-9), 4), exp_click_rate=round(exp_credit / n, 4),
                   choice_rate=round(n_choice / n, 4), tag=tag, **rows[a])
        res.append(row)
    # log everything (hidden), update the world, release feedback
    log = pl.DataFrame({"round": np.full(n * len(agents), r, np.int32),
                        "request_id": [q["request_id"] for q in req] * len(agents),
                        "user_id": np.tile(users, len(agents)),
                        "timestamp": np.tile([q["timestamp"] for q in req], len(agents)).astype(np.int64),
                        "agent": np.repeat(agents, n),
                        "item_id": O.T.ravel(), "p_item": p_item.T.ravel(), "owners": own.T.ravel(),
                        "chosen_item": np.tile(chosen, len(agents)),
                        "propensity": [m[1] for a in agents for m in meta[a]],
                        "tag": [m[2] for a in agents for m in meta[a]]},
                       schema_overrides={"propensity": pl.Float64, "tag": pl.Utf8})
    log.write_parquet(os.path.join(mdir, ".hidden", f"log_r{r}.parquet"))
    for i in np.flatnonzero(chosen >= 0):
        w.clicks[users[i]].append((int(chosen[i]), int(req[i]["timestamp"])))
    w.save(os.path.join(mdir, ".hidden", f"world_r{r}.pkl"))
    base = log.filter(pl.col("item_id") >= 0).with_columns(
        response=(pl.col("item_id") == pl.col("chosen_item")).cast(pl.Int8))
    for a in agents:
        if cfg["release"] == "all":
            fb = base.with_columns(agent=pl.when(pl.col("agent") == a).then(pl.lit("self")).otherwise(pl.col("agent")),
                                   propensity=pl.when(pl.col("agent") == a).then(pl.col("propensity")),
                                   tag=pl.when(pl.col("agent") == a).then(pl.col("tag")))
        else:
            fb = base.filter(pl.col("agent") == a).with_columns(agent=pl.lit("self"),
                                                               chosen_item=pl.lit(None, pl.Int64))
        os.makedirs(os.path.join(mdir, "released", a), exist_ok=True)
        fb.select(list(FB_SCHEMA)).cast(FB_SCHEMA).write_parquet(os.path.join(mdir, "released", a, f"r{r}.parquet"))
    with open(os.path.join(mdir, "results.tsv"), "a") as f:
        for row in res:
            f.write("\t".join(str(row[c]) for c in RES_COLS) + "\n")
    if verbose:
        print_results(res)
    return res


def print_results(res):
    cols = ["round", "agent", "kind", "status", "elapsed_s", "n_offers", "n_invalid", "share", "click_rate",
            "exp_share", "exp_click_rate", "choice_rate"]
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
    empty_feedback().write_parquet(fb_path)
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
