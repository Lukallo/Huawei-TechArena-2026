#!/usr/bin/env python3
"""Scenario sweep: every policy x every world x seeds, 4 rounds each, in process (same market code as run_round.py:
sim.market_step + rivals.RIVALS). Paired: within a (world, seed) every policy faces the same world, round-1 users,
rival random streams, user noise, drift / new items and skip coins; they differ only through their own offers.

  python phase2/market/sweep.py --out DIR [--seeds 0,1,2] [--workers 2] [--threads 2] [--users 1500 --items 600
         --n-req 600] [--worlds base,h2_clones,...] [--policies laneA,learner,...]
  python phase2/market/sweep.py --out DIR --report-only        # rebuild the report from DIR/rows.parquet

Writes DIR/rows.parquet (one row per world, seed, policy, round) and DIR/SWEEP.md (world x policy table, median /
worst-case ranking, the decision under the pre-registered rule in phase2/market/SWEEP_PREREG.md, clone findings,
switch rules). A job = one (world, seed): its lane A model is fitted once and shared by every lane-A-based policy
(the history file is the same in every round). Jobs run in parallel (--workers); each job uses --threads threads.
Cached: a job whose rows exist in DIR/jobs/ is not re-run.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from threadcap import cap_threads, early_threads  # noqa: E402  (stdlib only: before numpy / polars)

if __name__ == "__main__":                 # parent: cap now, before numpy / polars below are imported
    cap_threads(early_threads("2"))

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "agents"), os.path.join(HERE, "agents", "stateless")]

V2_RIVALS = ["popular", "recent", "coclick"]
V3_FULL = dict(typed=True, new_items=-1, new_boost=0.5, drift=0.2, fatigue=0.15, session_len=2)  # -1: 5% of items

# name -> (generator kwargs, v3 dynamics, rivals, release). Generator defaults: beta 4.7, gamma 0.3, c0 2.8.
WORLDS = {
    "base":        ({}, {}, V2_RIVALS, "own"),
    "beta_lo":     (dict(beta=2.35), {}, V2_RIVALS, "own"),
    "beta_hi":     (dict(beta=7.05), {}, V2_RIVALS, "own"),
    "gamma_lo":    (dict(gamma=0.15), {}, V2_RIVALS, "own"),
    "gamma_hi":    (dict(gamma=0.45), {}, V2_RIVALS, "own"),
    "c0_lo":       (dict(c0=1.4), {}, V2_RIVALS, "own"),
    "c0_hi":       (dict(c0=4.2), {}, V2_RIVALS, "own"),
    "popbias":     (dict(pop_w=1.0), {}, V2_RIVALS, "own"),
    "novelty":     (dict(gamma=-0.5), dict(new_items=-1, new_boost=1.0, fatigue=0.3), V2_RIVALS, "own"),
    "hist_short":  (dict(hist_days=2), {}, V2_RIVALS, "own"),
    "hist_long":   (dict(hist_days=14), {}, V2_RIVALS, "own"),
    "cold20":      (dict(cold_frac=0.2), {}, V2_RIVALS, "own"),
    "cold50":      (dict(cold_frac=0.5), {}, V2_RIVALS, "own"),
    "h3_bots":     ({}, {}, ["popular", "topscore", "coclick"], "own"),
    "h2_clones":   ({}, {}, ["clone1", "clone2"], "own"),
    "h2_twin":     ({}, {}, ["clone0", "clone1"], "own"),
    "h2_mix":      ({}, {}, ["clone1", "recent", "popular"], "own"),
    "release_all": ({}, {}, V2_RIVALS, "all"),
    "v3_typed":    ({}, dict(typed=True), V2_RIVALS, "own"),
    "v3_full":     ({}, V3_FULL, V2_RIVALS, "own"),
    "h2_v3":       ({}, V3_FULL, ["clone1", "clone2"], "own"),
}

POLICIES = ["baseline", "greedy", "compete.5", "compete1", "compete_mnl", "learner", "laneA", "laneA_mask",
            "laneA_2nd", "laneA_3rd", "laneA_pen.5", "laneA_pen1", "laneA_mnlclone"]

# ---- extension grid (9 Nov 13:25 scope extension; pre-registered in SWEEP_PREREG.md part 2)
# C: user model x rivals x collision rule. U1 = soft MNL + no-click (v2), U2 = hard threshold + argmax,
# U3 = threshold + uniform pick among offers above the user's c_u, U4 = MNL + position bonus 0.5 for the first-listed
# offer (listing order seeded random per request). The history is always the v2 generator: only the market's
# listener changes (assumption: the logged data come from the same users before the market).
BOTS, CLONES = ["popular", "topscore", "coclick"], ["clone1", "clone2"]
U_MODELS = {"U1": {}, "U2": dict(choice_model="hard"), "U3": dict(choice_model="threshold"), "U4": dict(pos_bonus=0.5)}
GRID_C = {f"C_{u}_{rn}_{col}": ({}, dict(uv, collision=col), riv, "own")
          for u, uv in U_MODELS.items() for rn, riv in (("bots", BOTS), ("clones", CLONES))
          for col in ("split", "first", "none", "fastest")}
# B: mechanics (bot rivals unless named)
GRID_B = {
    "B_offer_fatigue": ({}, dict(offer_fatigue=0.3), BOTS, "own"),
    "B_click_fatigue": ({}, dict(fatigue=0.3), BOTS, "own"),
    "B_novelty":       ({}, dict(new_items=-1, new_boost=1.0), BOTS, "own"),
    "B_crowd_bots":    ({}, dict(crowding=0.5), BOTS, "own"),
    "B_crowd_clones":  ({}, dict(crowding=0.5), CLONES, "own"),
    "B_values":        ({}, dict(item_value_sigma=0.7), BOTS, "own"),
    "B_aclones":       ({}, {}, ["aclone1", "aclone2"], "own"),
}
V3_WORLDS = list(WORLDS)
WORLDS.update(GRID_C)
WORLDS.update(GRID_B)
EXT_POLICIES = ["baseline", "compete_mnl", "learner", "laneA", "laneA_mask", "laneA_2nd", "laneA_pen.5",
                "laneA_mnlclone", "laneA_L1", "laneA_fv.3", "laneA_fv1", "laneA_w"]
V3_POLICIES = list(POLICIES)
POLICIES = POLICIES + [p for p in EXT_POLICIES if p not in POLICIES]
GRIDS = {"v3": (V3_WORLDS, V3_POLICIES), "C": (list(GRID_C), EXT_POLICIES[:-1]), "B": (list(GRID_B), EXT_POLICIES)}

# ---- part 3 (9 Nov ~14:40, after muthur's public-data runs; SWEEP_PREREG.md part 3)
# KuaiRand-like worlds: weak taste (beta 2.0), event click share ~0.5 (c0 2.5); and the same with strong
# re-consumption (gamma 1.5). Recent-first policies with a relative margin m.
GRID_K = {"kuai_weak": (dict(beta=2.0, c0=2.5), {}, V2_RIVALS, "own"),
          "kuai_repeat": (dict(beta=2.0, gamma=1.5, c0=2.5), {}, V2_RIVALS, "own")}
WORLDS.update(GRID_K)
RF_POLICIES = ["recentfirst.05", "recentfirst.2", "recentfirst.5"]
POLICIES = POLICIES + RF_POLICIES
GRIDS["R"] = (V3_WORLDS + list(GRID_K), V3_POLICIES + RF_POLICIES)

# ---- part 5 (13 Nov, organisers' Phase 2 instructions; SWEEP_PREREG.md part 5): FACTS: score = P(our item chosen |
# a click on the pooled slate of all teams' items), duplicates EACH get full credit, release = all. Grid F: user
# models U1-U4 x {bots, clones} under collision='full' and release='all', plus a twin, a 5-team crowd and new items /
# drift. The decision metric is cond_share (sim.market_step).
F_DYN = dict(new_items=-1, new_boost=0.5, drift=0.2)
GRID_F = {f"F_{u}_{rn}": ({}, dict(uv, collision="full"), riv, "all")
          for u, uv in U_MODELS.items() for rn, riv in (("bots", BOTS), ("clones", CLONES))}
GRID_F.update({
    "F_U1_twin":       ({}, dict(collision="full"), ["clone0", "clone1"], "all"),
    "F_U1_crowd":      ({}, dict(collision="full"), ["popular", "recent", "coclick", "clone1", "clone2"], "all"),
    "F_U1_bots_dyn":   ({}, dict(F_DYN, collision="full"), BOTS, "all"),
    "F_U1_clones_dyn": ({}, dict(F_DYN, collision="full"), CLONES, "all"),
})
WORLDS.update(GRID_F)
F_POLICIES = ["laneA", "laneA_mask", "laneA_mnlclone", "laneA_2nd", "baseline", "recentfirst.05", "recentfirst.2",
              "recentfirst.5", "greedy", "compete.5", "compete1", "compete_mnl"]
F_EXPLORATORY = ["laneA_mnlfull", "laneA_maskx"]           # reported, NOT eligible for the decision (registered as exploratory)
POLICIES = POLICIES + F_EXPLORATORY
GRIDS["F"] = (list(GRID_F), F_POLICIES + F_EXPLORATORY)

# ---- part 6 (13 Nov, vincent; pre-registered in PR #61 before running): the lane A GBDT trained for the official
# objective. Each variant is plain greedy laneA (best item) with ANOTHER fitted model; laneA_s1 = laneA with GBDT
# seed 1 (the noise control: same recipe, another seed).
LANEA_VARIANTS = {"laneA_choice": dict(target="choice"), "laneA_clickcond": dict(target="clickcond"),
                  "laneA_s1": dict(seed=1)}
POLICIES = POLICIES + list(LANEA_VARIANTS)
GRIDS["F6"] = (list(GRID_F), ["laneA"] + list(LANEA_VARIANTS))
WORLDS["F_U1_bots_cold20"] = (dict(cold_frac=0.2), dict(collision="full"), BOTS, "all")   # exploratory (part 6)

# ---- part 4 (review 9 Nov ~15:30): learner variants where learning can act (SWEEP_PREREG.md part 4)
LEARNER_CFG = {
    "learner": {},
    "learner_n10": dict(min_n=10),                                            # 5 arms, eps 0.10, min_n 10
    "learner2_mnl": dict(arms=(0, 4), eps={1: 0.2, 2: 0.2}, min_n=10),        # best-masked vs mnlclone
    "learner2_rec": dict(arms=(0, 3), eps={1: 0.2, 2: 0.2}, min_n=10),        # best-masked vs recent
}
L_POLICIES = ["learner_n10", "learner2_mnl", "learner2_rec"]
POLICIES = POLICIES + L_POLICIES
GRIDS["L"] = (V3_WORLDS + list(GRID_K), ["laneA_mask", "learner"] + L_POLICIES)
# nominal answer time (s) of our policies for collision='fastest' (rivals: rivals.RIVAL_LATENCY); the lane A family
# ties with the clone teams (2.0 s) and the tie is broken by the seeded listing order
POLICY_LATENCY = {"baseline": 0.1, "greedy": 1.0, "compete.5": 1.0, "compete1": 1.0, "compete_mnl": 1.0}


# ------------------------------------------------------------------ policies (in process; same code as the agents)

def make_policy(name, ctx):
    """name -> f(req, fb, rnd) -> (items, propensity|None, tag|None). ctx holds hist, n_items, the lane A model."""
    import offerlib as ol
    import lanea_lib as la

    def offerlib_model(req, fb):
        return ol.Model(ctx["hist"], req, ctx["n_items"](), fb)

    def f(req, fb, rnd):
        if name == "baseline":
            return np.array(ol.recent_or_popular(req, ctx["hist"]), np.int64), None, None
        if name in ("greedy", "compete.5", "compete1", "compete_mnl"):
            m = offerlib_model(req, fb)
            hists = [np.array(q["history_item_ids"], np.int64) for q in req]
            cand = m.candidates(hists, 100)
            sc = m.score(hists, cand)
            if name == "greedy":
                return ol.policy(sc, cand, None, 0.0), None, None
            rates, _ = ol.rival_rates(m, fb)
            rp = ol.rival_prob(m, hists, cand, rates)
            if name == "compete_mnl":
                return ol.policy_mnl(sc, cand, rp), None, None
            return ol.policy(sc, cand, rp, {"compete.5": 0.5, "compete1": 1.0}[name]), None, None
        if name in LANEA_VARIANTS:
            cand, p = la.ranked(ctx["laneA_variant"](name), req, 50)
            return la.pick_rank(cand, p, 0), None, None
        m = ctx["laneA"]()
        if name in LEARNER_CFG:
            import slearn
            items, prop, arm, _, _ = slearn.act(m, req, fb, dict(slearn.CFG, **LEARNER_CFG[name]))
            return items, prop, arm
        if name == "laneA_maskx":                   # part 5b (exploratory): mask a rejected item only if no rival
            cand, p = la.ranked(m, req, 50)          # ever offered it to this user (release=all shows rival rows):
            if fb is not None and fb.height:          # under full credit an item rivals keep in the slate costs
                own = fb.filter(pl.col("agent") == "self")   # nothing to share, so masking it only dilutes
                rej = own.filter(pl.col("response") == 0).select("user_id", "item_id")
                riv = fb.filter(pl.col("agent") != "self").select("user_id", "item_id").unique()
                rej = rej.join(riv, on=["user_id", "item_id"], how="anti").group_by("user_id").agg("item_id")
                rej = {u: set(i) for u, i in rej.iter_rows()}
                for r_, q in enumerate(req):
                    bad_ = rej.get(q["user_id"])
                    if bad_:
                        b = np.isin(cand[r_], list(bad_))
                        if (~b & np.isfinite(p[r_])).any():
                            p[r_] = np.where(b, -np.inf, p[r_])
                o = np.argsort(-p, 1, kind="stable")
                cand, p = np.take_along_axis(cand, o, 1), np.take_along_axis(p, o, 1)
            return la.pick_rank(cand, p, 0), None, None
        if name == "laneA_mask":                    # the learner's arm 0 without exploration: best item after
            import slearn                           # masking items this user rejected / skipped from us before
            return slearn.arm_picks(m, req, fb)[0], None, None
        cand, p = la.ranked(m, req, 50)
        if name.startswith("laneA_pen"):
            return la.pick_penalty(cand, p, la.rival_p_heur(m, req, cand), float(name[len("laneA_pen"):])), None, None
        if name == "laneA_mnlfull":
            return la.pick_mnl_full(m, req, cand, p), None, None
        if name == "laneA_mnlclone":
            return la.pick_mnl_clone(cand, p, 1.0), None, None
        if name == "laneA_L1":
            return la.pick_level1(m, req, cand, p), None, None
        if name.startswith("laneA_fv"):
            return la.pick_future(req, cand, p, float(name[len("laneA_fv"):])), None, None
        if name.startswith("recentfirst"):
            return la.pick_recent_first(req, cand, p, float(name[len("recentfirst"):])), None, None
        if name == "laneA_w":
            return la.pick_weighted(cand, p, ctx["value"]()), None, None
        return la.pick_rank(cand, p, {"laneA": 0, "laneA_2nd": 1, "laneA_3rd": 2}[name]), None, None
    return f


# ------------------------------------------------------------------ one job = one (world, seed), all policies

_MODEL_CACHE = {}
_VARIANT_CACHE = {}


def thread_probe(_=None):
    """(polars pool size, OS threads of this process) after a polars and a numpy call: used by the thread test."""
    import polars as pl_
    pl_.DataFrame({"a": np.arange(100000)}).select(pl_.col("a").sum())
    np.linalg.svd(np.random.default_rng(0).standard_normal((300, 300)))
    return pl_.thread_pool_size(), len(os.listdir("/proc/self/task"))


def run_job(job):
    world, seed, policies, a = job
    cap_threads(a["threads"])         # LightGBM / OpenMP read these at use; polars was capped at import (inherited)
    import sim
    import lanea_lib as la
    from rivals import Stats
    gen, v3, rivals, release = WORLDS[world]
    v3 = dict(v3)
    if v3.get("new_items") == -1:
        v3["new_items"] = max(1, a["items"] // 20)
    t0 = time.time()
    if a.get("from_synth"):                 # a make_synth / phase2/data/adapters.py folder: same world every seed
        w0, hist = sim.World.from_synth(a["from_synth"])
        w0.v3.update(v3)
    else:
        w0, hist = sim.World.generate(a["users"], a["items"], seed, **gen, v3=v3)
    mkey = (repr(sorted(gen.items())), seed, a["users"], a["items"], a.get("from_synth"))

    def lane_a():                         # cached per process: worlds that share the generator share the fit
        if mkey not in _MODEL_CACHE:
            _MODEL_CACHE.clear()
            _MODEL_CACHE[mkey] = la.fit(hist, w0.n_items)
        return _MODEL_CACHE[mkey]

    def lane_a_variant(name):              # per job: one fit per variant, shared by its rounds
        if name not in _VARIANT_CACHE or _VARIANT_CACHE[name][0] != mkey:
            t_ = time.time()
            _VARIANT_CACHE[name] = (mkey, la.fit(hist, w0.n_items, **LANEA_VARIANTS[name]), time.time() - t_)
        return _VARIANT_CACHE[name][1]

    stats_cache = {}
    out = []
    for pol in policies:
        w = copy.deepcopy(w0)
        ctx = dict(hist=hist, n_items=lambda: w.n_items, laneA=lane_a, value=lambda: getattr(w, "value", None),
                   laneA_variant=lane_a_variant)
        f = make_policy(pol, ctx)
        fbs = {}
        for r in range(1, a["n_rounds"] + 1):
            if not w.is_v2:
                w.advance(r, seed)
            req = sim.make_requests(w, r, a["n_req"], seed, sim.t_end_of(w) + (r - 1) * sim.DAY)
            n = len(req)
            fb_us = pl.concat(fbs["us"]) if fbs.get("us") else sim.empty_feedback(bool(w.opt("typed")),
                                                                                   w.opt("session_len") > 1)
            t = time.time()
            items, prop, tag = f(req, fb_us, r)
            el = time.time() - t
            if w.n_items not in stats_cache:
                stats_cache[w.n_items] = Stats(hist, w.n_items)
            empty = sim.empty_feedback(bool(w.opt("typed")), w.opt("session_len") > 1)
            riv = sim.rival_offers(rivals, stats_cache[w.n_items], req,
                                   lambda rn: pl.concat(fbs[rn]) if fbs.get(rn) else empty, seed, r)
            offers = {"us": np.asarray(items, np.int64), **riv}
            meta = {k: [(None, None, None)] * n for k in offers}
            if prop is not None:
                meta["us"] = [(int(i), float(p), str(int(g))) for i, p, g in zip(items, prop, tag)]
            from rivals import RIVAL_LATENCY
            lat = {"us": POLICY_LATENCY.get(pol, 2.0), **{f"rival_{chr(65 + k)}": RIVAL_LATENCY.get(rv_, 1.0)
                                                         for k, rv_ in enumerate(rivals)}}
            rows, _, released = sim.market_step(w, req, offers, meta, seed, r, release, latency=lat)
            for k, v in released.items():
                fbs.setdefault(k, []).append(v)
            us = rows["us"]
            rv = [rows[k]["exp_share"] for k in riv]
            out.append(dict(world=world, seed=seed, policy=pol, round=r, exp_share=us["exp_share"], share=us["share"],
                            cond_share=us["cond_share"],
                            exp_click_rate=us["exp_click_rate"], collide=us["collide"],
                            best_rival_exp_share=max(rv) if rv else 0.0, policy_s=round(el, 2),
                            nonprior=float(np.mean(np.asarray(tag) != 0)) if tag is not None else float("nan"),
                            n_req=n, n_items=w.n_items))
    print(f"[sweep] {world} seed {seed}: {len(policies)} policies in {time.time() - t0:.0f}s", file=sys.stderr,
          flush=True)
    return out


# ------------------------------------------------------------------ report

def report(rows: pl.DataFrame, prereg_path, out_md, cfg_line=""):
    """World x policy table + the pre-registered decision (SWEEP_PREREG.md)."""
    seeds = sorted(rows["seed"].unique().to_list())
    worlds = [w for w in WORLDS if w in set(rows["world"].to_list())]
    pols = [p for p in POLICIES if p in set(rows["policy"].to_list())]
    # mean over rounds per (world, seed, policy), then mean over seeds
    ws = rows.group_by("world", "seed", "policy").agg(pl.col("exp_share").mean().alias("v"),
                                                      pl.col("exp_share").filter(pl.col("round") == 1).mean()
                                                      .alias("v1"),
                                                      pl.col("collide").mean().alias("col"))
    wp = ws.group_by("world", "policy").agg(pl.col("v").mean(), pl.col("v1").mean(), pl.col("col").mean())
    V = {(w, p): v for w, p, v in wp.select("world", "policy", "v").iter_rows()}
    V1 = {(w, p): v for w, p, v in wp.select("world", "policy", "v1").iter_rows()}
    COL = {(w, p): v for w, p, v in wp.select("world", "policy", "col").iter_rows()}
    PS = {(w, s, p): v for w, s, p, v in ws.select("world", "seed", "policy", "v").iter_rows()}
    L = []
    L.append(f"# Scenario sweep results\n\n{cfg_line}\nSeeds {seeds}. Cell = our expected choice share (sum of MNL "
             "probabilities with split credit / expected choices; skips earn nothing in typed worlds), mean over the "
             "4 rounds and the seeds. **Bold** = best in the world. Paired: same worlds, users, rivals and noise "
             "for every policy.\n")
    L.append("| world | " + " | ".join(pols) + " |")
    L.append("|---|" + "---|" * len(pols))
    for w in worlds:
        best = max(V.get((w, p), -1) for p in pols)
        L.append(f"| {w} | " + " | ".join(
            (f"**{V[(w, p)]:.3f}**" if abs(V[(w, p)] - best) < 1e-9 else f"{V[(w, p)]:.3f}") if (w, p) in V else "-"
            for p in pols) + " |")
    # ranking: regret vs the best policy in each world
    reg = {p: [V[(w, p)] - max(V[(w, q)] for q in pols if (w, q) in V) for w in worlds if (w, p) in V] for p in pols}
    shr = {p: [V[(w, p)] for w in worlds if (w, p) in V] for p in pols}
    base_gap = {p: [V[(w, p)] - V[(w, "baseline")] for w in worlds if (w, p) in V and (w, "baseline") in V]
                for p in pols}
    L.append("\n## Ranking over worlds\n")
    L.append("| policy | median share | worst share (world) | median regret | worst regret (world) | "
             "worst vs baseline | round-1 median |")
    L.append("|---|---|---|---|---|---|---|")
    wn = [w for w in worlds]
    order = sorted(pols, key=lambda p: -np.median(reg[p]))
    for p in order:
        ws_ = [w for w in wn if (w, p) in V]
        i_min = int(np.argmin(shr[p]))
        i_reg = int(np.argmin(reg[p]))
        L.append(f"| {p} | {np.median(shr[p]):.3f} | {shr[p][i_min]:.3f} ({ws_[i_min]}) | {np.median(reg[p]):+.3f} | "
                 f"{reg[p][i_reg]:+.3f} ({ws_[i_reg]}) | "
                 f"{min(base_gap[p]) if base_gap[p] else float('nan'):+.3f} | "
                 f"{np.median([V1[(w, p)] for w in ws_]):.3f} |")
    # pre-registered decision
    L.append("\n## Decision (rule pre-registered in `phase2/market/SWEEP_PREREG.md`)\n")
    elig = [p for p in pols if base_gap[p] and min(base_gap[p]) >= -0.010]
    top = max(np.median(reg[p]) for p in elig) if elig else None
    near = [p for p in elig if np.median(reg[p]) >= top - 0.005] if elig else []
    chosen = max(near, key=lambda p: min(reg[p])) if near else None
    L.append(f"- Eligible (never more than 0.010 below baseline in any world): {', '.join(elig) or 'none'}")
    L.append(f"- Within 0.005 of the best median regret ({top:+.3f}): {', '.join(near)}" if near else "- none")
    L.append(f"- **Chosen default: `{chosen}`** (best worst-case regret among those).")
    # clone question
    L.append("\n## Clone rivals (H2): collision rate and 2nd-best / penalty vs lane A best\n")
    cw = [w for w in worlds if w.startswith("h2_") or "_clones" in w or w == "B_aclones"]
    if cw and "laneA" in pols:
        L.append("| world | laneA collision rate | " + " | ".join(
            f"{p} - laneA (per seed; mean)" for p in pols if p.startswith("laneA_") or p == "learner") + " |")
        L.append("|---|---|" + "---|" * len([p for p in pols if p.startswith("laneA_") or p == "learner"]))
        for w in cw:
            cells = []
            for p in pols:
                if not (p.startswith("laneA_") or p == "learner"):
                    continue
                d = [PS[(w, s, p)] - PS[(w, s, "laneA")] for s in seeds if (w, s, p) in PS and (w, s, "laneA") in PS]
                se = np.std(d, ddof=1) / np.sqrt(len(d)) if len(d) > 1 else float("nan")
                ok = len(d) >= 3 and all(x > 0 for x in d) and np.mean(d) >= 2 * se
                cells.append(" ".join(f"{x:+.3f}" for x in d) + f"; {np.mean(d):+.3f}" + (" PASS" if ok else ""))
            L.append(f"| {w} | {COL.get((w, 'laneA'), float('nan')):.2f} | " + " | ".join(cells) + " |")
        L.append("\nPASS = pre-registered clone rule: positive on every seed and mean >= 2 SE (SE over seeds).")
    L.append("\nCollision rate of each policy (share of our offers that some rival also offered), mean over rounds:\n")
    L.append("| world | " + " | ".join(pols) + " |")
    L.append("|---|" + "---|" * len(pols))
    for w in worlds:
        L.append(f"| {w} | " + " | ".join(f"{COL[(w, p)]:.2f}" if (w, p) in COL else "-" for p in pols) + " |")
    # best per world -> switch rules
    L.append("\n## Best policy per world (input for the switch rules)\n")
    for w in worlds:
        b = sorted(pols, key=lambda p: -V.get((w, p), -1))[:3]
        L.append(f"- {w}: " + ", ".join(f"{p} {V[(w, p)]:.3f}" for p in b) +
                 (f"; chosen default {chosen} {V[(w, chosen)]:.3f}" if chosen and (w, chosen) in V else ""))
    L += report_ext(V, PS, seeds, worlds, pols)
    open(out_md, "w").write("\n".join(L) + "\n")
    return chosen


def _paired(PS, seeds, w, p, q):
    d = [PS[(w, s, p)] - PS[(w, s, q)] for s in seeds if (w, s, p) in PS and (w, s, q) in PS]
    return d


def report_ext(V, PS, seeds, worlds, pols):
    """Extra sections for the extension grids: marginals over user model / rivals / collision rule (grid C), each
    policy's worst world, and the paired mechanics comparisons (grid B)."""
    L = []
    cw = [w for w in worlds if w.startswith("C_")]
    if cw:
        L.append("\n## Grid C marginals: mean share over the other two axes and the seeds\n")
        for axis, pos, labels in (("user model", 1, list(U_MODELS)), ("rivals", 2, ["bots", "clones"]),
                                  ("collision rule", 3, ["split", "first", "none", "fastest"])):
            L.append(f"\n**By {axis}**\n")
            L.append("| policy | " + " | ".join(labels) + " | worst cell (world) |")
            L.append("|---|" + "---|" * (len(labels) + 1))
            for p in pols:
                cells = []
                for lab in labels:
                    v = [V[(w, p)] for w in cw if w.split("_")[pos] == lab and (w, p) in V]
                    cells.append(f"{np.mean(v):.3f}" if v else "-")
                vv = [(V[(w, p)], w) for w in cw if (w, p) in V]
                mn = min(vv) if vv else (float("nan"), "-")
                L.append(f"| {p} | " + " | ".join(cells) + f" | {mn[0]:.3f} ({mn[1]}) |")
    bw = [w for w in worlds if w.startswith("B_")]
    if bw:
        L.append("\n## Grid B mechanics: paired differences (per seed; mean)\n")
        pairs = [("baseline", "laneA", "re-offer recent favourite vs lane A best"),
                 ("laneA_fv1", "laneA", "future value (fv 1.0) vs myopic lane A"),
                 ("laneA_fv.3", "laneA", "future value (fv 0.3) vs myopic lane A"),
                 ("laneA_w", "laneA", "value-weighted objective vs unweighted"),
                 ("laneA_L1", "laneA", "level-1 best response vs lane A best"),
                 ("laneA_2nd", "laneA", "2nd-best vs best"),
                 ("learner", "laneA", "stateless learner vs lane A best")]
        L.append("| world | " + " | ".join(f"{a} - {b}" for a, b, _ in pairs) + " |")
        L.append("|---|" + "---|" * len(pairs))
        for w in bw + [x for x in worlds if x in ("C_U1_bots_split", "C_U1_clones_split")]:
            cells = []
            for a, b, _ in pairs:
                d = _paired(PS, seeds, w, a, b)
                cells.append((" ".join(f"{x:+.3f}" for x in d) + f"; {np.mean(d):+.3f}") if d else "-")
            L.append(f"| {w} | " + " | ".join(cells) + " |")
        L.append("\n" + "; ".join(f"`{a} - {b}`: {t}" for a, b, t in pairs) + ".")
    return L


def report_full(rows: pl.DataFrame, out_md, cfg_line="", select=(0, 1, 2), confirm=(3, 4, 5)):
    """Grid F (SWEEP_PREREG.md part 5): metric cond_share (mean over rows of P(ours | a click), full credit to
    duplicates). Per half: eligible = in NO world is the paired mean difference vs laneA (mean over rounds, per seed)
    below -2 SE (SE over the half's seeds); pick = eligible registered policy with the best median over worlds.
    Mask question: D = median over worlds of mean(laneA_mask - laneA)."""
    worlds = [w for w in WORLDS if w in set(rows["world"].to_list())]
    pols = [p for p in POLICIES if p in set(rows["policy"].to_list())]
    ws = rows.group_by("world", "seed", "policy").agg(pl.col("cond_share").mean().alias("v"),
                                                      pl.col("exp_share").mean().alias("x"),
                                                      pl.col("collide").mean().alias("col"))
    PS = {(w, s, p): v for w, s, p, v in ws.select("world", "seed", "policy", "v").iter_rows()}
    PX = {(w, s, p): v for w, s, p, v in ws.select("world", "seed", "policy", "x").iter_rows()}
    PC = {(w, s, p): v for w, s, p, v in ws.select("world", "seed", "policy", "col").iter_rows()}
    have = set(rows["seed"].unique().to_list())
    L = [f"# Grid F: full credit to duplicates, conditional on a click (SWEEP_PREREG.md part 5)\n\n{cfg_line}\n"
         "Cell = cond_share: mean over rows of P(our item chosen | a click on the pooled slate), expected values, "
         "mean over the 4 rounds and the half's seeds. Exploratory (not eligible): " + ", ".join(F_EXPLORATORY) + ".\n"]
    out = {}
    for half, seeds in (("select", select), ("confirm", confirm)):
        seeds = [s for s in seeds if s in have]
        if not seeds:
            continue
        V = {(w, p): np.mean([PS[(w, s, p)] for s in seeds]) for w in worlds for p in pols
             if all((w, s, p) in PS for s in seeds)}
        L.append(f"\n## {half} (seeds {seeds})\n")
        L.append("| world | " + " | ".join(pols) + " |")
        L.append("|---|" + "---|" * len(pols))
        for w in worlds:
            best = max(V.get((w, p), -1) for p in pols)
            L.append(f"| {w} | " + " | ".join((f"**{V[(w, p)]:.3f}**" if abs(V[(w, p)] - best) < 1e-9 else
                                               f"{V[(w, p)]:.3f}") if (w, p) in V else "-" for p in pols) + " |")
        L.append("\n| policy | median | worst (world) | worst paired diff vs laneA, in SE (world) | eligible | "
                 "median exp_share (old metric) | median collision |")
        L.append("|---|---|---|---|---|---|---|")
        stat = {}
        for p in pols:
            sh = [(V[(w, p)], w) for w in worlds if (w, p) in V]
            zs = []
            for w in worlds:
                d = np.array(_paired(PS, seeds, w, p, "laneA"))
                if len(d) < 2:
                    continue
                se = d.std(ddof=1) / np.sqrt(len(d))
                z = (d.mean() / se) if se > 0 else (0.0 if d.mean() == 0 else np.sign(d.mean()) * np.inf)
                zs.append((z, d.mean(), w, se))
            zmin = min(zs)[:3] if zs else (0.0, 0.0, "-")
            elig = p not in F_EXPLORATORY and all(m >= -2 * se for _, m, _, se in zs)
            med = float(np.median([v for v, _ in sh]))
            mx = float(np.median([np.mean([PX[(w, s, p)] for s in seeds]) for w in worlds]))
            mc = float(np.median([np.mean([PC[(w, s, p)] for s in seeds]) for w in worlds]))
            stat[p] = (med, min(sh), zmin, elig)
            L.append(f"| {p} | {med:.4f} | {min(sh)[0]:.3f} ({min(sh)[1]}) | {zmin[0]:+.1f} ({zmin[1]:+.4f}, "
                     f"{zmin[2]}) | {'yes' if elig else ('exploratory' if p in F_EXPLORATORY else 'NO')} | {mx:.4f} | "
                     f"{mc:.2f} |")
        el = [p for p in pols if stat[p][3]]
        pick = max(el, key=lambda p: stat[p][0]) if el else None
        dm = {w: float(np.mean(_paired(PS, seeds, w, "laneA_mask", "laneA"))) for w in worlds
              if _paired(PS, seeds, w, "laneA_mask", "laneA")}
        D = float(np.median(list(dm.values()))) if dm else float("nan")
        out[half] = dict(pick=pick, D=D, mask_elig=stat.get("laneA_mask", (0, 0, 0, False))[3], stat=stat)
        L.append(f"\n- **Pick ({half}): `{pick}`** (eligible: {', '.join(el)})")
        L.append(f"- laneA_mask - laneA per world (per seed; mean): " + "; ".join(
            f"{w} " + " ".join(f"{x:+.4f}" for x in _paired(PS, seeds, w, "laneA_mask", "laneA")) + f" ({dm[w]:+.4f})"
            for w in dm))
        L.append(f"- D = median over worlds of mean(laneA_mask - laneA) = {D:+.4f}")
    if "select" in out and "confirm" in out:
        a, b = out["select"], out["confirm"]
        gen = a["pick"] if a["pick"] == b["pick"] else None
        if a["D"] > 0 and b["D"] > 0 and a["mask_elig"] and b["mask_elig"]:
            mv = "laneA_mask beats laneA (D > 0 on both halves, mask eligible on both): keep laneA_mask"
        elif a["D"] < 0 and b["D"] < 0 and not (a["mask_elig"] and b["mask_elig"]):
            mv = "laneA beats laneA_mask (D < 0 on both halves, mask > 2 SE worse somewhere): switch to plain laneA"
        else:
            mv = "no confirmed difference: keep laneA_mask (status quo, pre-registered tie rule)"
        L.append("\n## Decision (pre-registered, SWEEP_PREREG.md part 5)\n")
        L.append(f"- R1 general pick: select `{a['pick']}`, confirm `{b['pick']}` -> "
                 + (f"**adopt `{gen}`**" if gen else "no confirmed pick; fall back to R2"))
        L.append(f"- R2 mask vs plain laneA: D select {a['D']:+.4f}, confirm {b['D']:+.4f}; mask eligible "
                 f"{a['mask_elig']}/{b['mask_elig']} -> **{mv}**")
    open(out_md, "w").write("\n".join(L) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--users", type=int, default=1500)
    ap.add_argument("--items", type=int, default=600)
    ap.add_argument("--n-req", type=int, default=600)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--grid", default="v3", choices=list(GRIDS),
                    help="v3 = the 21 v3 worlds x 13 policies; C = user model x rivals x collision (32 worlds); R = v3 + "
                         "KuaiRand-like worlds x v3 + recent-first policies; "
                         "B = mechanics (7 worlds); --worlds / --policies override")
    ap.add_argument("--worlds", default=None)
    ap.add_argument("--policies", default=None)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--from-synth", default=None, help="world + history from a make_synth.py / phase2/data/adapters.py "
                    "folder (generator kwargs of the worlds are ignored; rivals, v3 options and seeds still vary)")
    x = ap.parse_args()
    os.makedirs(os.path.join(x.out, "jobs"), exist_ok=True)
    cfg = dict(users=x.users, items=x.items, n_req=x.n_req, n_rounds=x.rounds, threads=x.threads,
               from_synth=os.path.abspath(x.from_synth) if x.from_synth else None)
    worlds = [w for w in (x.worlds or ",".join(GRIDS[x.grid][0])).split(",") if w]
    pols = [p for p in (x.policies or ",".join(GRIDS[x.grid][1])).split(",") if p]
    bad = [w for w in worlds if w not in WORLDS] + [p for p in pols if p not in POLICIES]
    if bad:
        raise SystemExit(f"unknown worlds/policies {bad}")
    seeds = [int(s) for s in x.seeds.split(",")]
    tag = f"u{x.users}_i{x.items}_n{x.n_req}_r{x.rounds}" + (
        "_fs" + os.path.basename(os.path.normpath(x.from_synth)) if x.from_synth else "")
    if not x.report_only:
        jobs = []
        for w in worlds:
            for s in seeds:
                p = os.path.join(x.out, "jobs", f"{w}_s{s}_{tag}.parquet")
                if os.path.exists(p):
                    have = set(pl.read_parquet(p)["policy"].unique().to_list())
                    if set(pols) <= have:
                        continue
                jobs.append((w, s, pols, cfg))
        print(f"{len(jobs)} jobs ({len(worlds)} worlds x {len(seeds)} seeds, {len(pols)} policies), "
              f"{x.workers} workers", flush=True)
        t0 = time.time()
        # spawn, not fork: the parent has used polars (cached jobs), whose thread pool deadlocks in a fork.
        # Spawned workers inherit os.environ (capped above) and import polars only after it is set.
        cap_threads(x.threads)
        with ProcessPoolExecutor(x.workers, mp_context=mp.get_context("spawn")) as ex:
            futs = {ex.submit(run_job, j): j for j in jobs}
            for k, fu in enumerate(as_completed(futs)):
                w, s = futs[fu][:2]
                res = pl.DataFrame(fu.result())
                p = os.path.join(x.out, "jobs", f"{w}_s{s}_{tag}.parquet")
                if os.path.exists(p):
                    old = pl.read_parquet(p)
                    res = pl.concat([old.filter(~pl.col("policy").is_in(pols)), res], how="diagonal_relaxed")
                res.write_parquet(p)
                print(f"  done {k + 1}/{len(jobs)} {w} s{s} ({time.time() - t0:.0f}s)", flush=True)
    parts = [pl.read_parquet(os.path.join(x.out, "jobs", f)) for f in sorted(os.listdir(os.path.join(x.out, "jobs")))
             if f.endswith(f"_{tag}.parquet")]
    rows = pl.concat(parts, how="diagonal_relaxed").filter(pl.col("world").is_in(worlds) & pl.col("policy").is_in(pols)
                                   & pl.col("seed").is_in(seeds))
    rows.write_parquet(os.path.join(x.out, "rows.parquet"))
    chosen = report(rows, os.path.join(HERE, "SWEEP_PREREG.md"), os.path.join(x.out, "SWEEP.md"),
                    f"Grid: {x.users} users, {x.items} items, {x.n_req} requests/round, {x.rounds} rounds.")
    if "cond_share" in rows.columns and all(w.startswith("F_") for w in worlds):
        report_full(rows, os.path.join(x.out, "FULLCREDIT.md"),
                    f"Grid: {x.users} users, {x.items} items, {x.n_req} requests/round, {x.rounds} rounds.")
        print(open(os.path.join(x.out, "FULLCREDIT.md")).read())
        return
    print(open(os.path.join(x.out, "SWEEP.md")).read())
    print(f"chosen default: {chosen}; rows {rows.height} -> {x.out}/rows.parquet")


if __name__ == "__main__":
    main()
