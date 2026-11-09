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
from concurrent.futures import ProcessPoolExecutor, as_completed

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
        m = ctx["laneA"]()
        if name == "learner":
            import slearn
            items, prop, arm, _, _ = slearn.act(m, req, fb)
            return items, prop, arm
        if name == "laneA_mask":                    # the learner's arm 0 without exploration: best item after
            import slearn                           # masking items this user rejected / skipped from us before
            return slearn.arm_picks(m, req, fb)[0], None, None
        cand, p = la.ranked(m, req, 50)
        if name.startswith("laneA_pen"):
            return la.pick_penalty(cand, p, la.rival_p_heur(m, req, cand), float(name[len("laneA_pen"):])), None, None
        if name == "laneA_mnlclone":
            return la.pick_mnl_clone(cand, p, 1.0), None, None
        return la.pick_rank(cand, p, {"laneA": 0, "laneA_2nd": 1, "laneA_3rd": 2}[name]), None, None
    return f


# ------------------------------------------------------------------ one job = one (world, seed), all policies

def run_job(job):
    world, seed, policies, a = job
    os.environ["N_THREADS"] = str(a["threads"])
    os.environ["OMP_NUM_THREADS"] = str(a["threads"])
    import sim
    import lanea_lib as la
    from rivals import Stats
    gen, v3, rivals, release = WORLDS[world]
    v3 = dict(v3)
    if v3.get("new_items") == -1:
        v3["new_items"] = max(1, a["items"] // 20)
    t0 = time.time()
    w0, hist = sim.World.generate(a["users"], a["items"], seed, **gen, v3=v3)
    model = {}

    def lane_a():
        if "m" not in model:
            model["m"] = la.fit(hist, w0.n_items, n_users=w0.n_users)
        return model["m"]

    stats_cache = {}
    out = []
    for pol in policies:
        w = copy.deepcopy(w0)
        ctx = dict(hist=hist, n_items=lambda: w.n_items, laneA=lane_a)
        f = make_policy(pol, ctx)
        fbs = {}
        for r in range(1, a["n_rounds"] + 1):
            if not w.is_v2:
                w.advance(r, seed)
            req = sim.make_requests(w, r, a["n_req"], seed, sim.T0 + 7 * sim.DAY + (r - 1) * sim.DAY)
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
            rows, _, released = sim.market_step(w, req, offers, meta, seed, r, release)
            for k, v in released.items():
                fbs.setdefault(k, []).append(v)
            us = rows["us"]
            rv = [rows[k]["exp_share"] for k in riv]
            out.append(dict(world=world, seed=seed, policy=pol, round=r, exp_share=us["exp_share"], share=us["share"],
                            exp_click_rate=us["exp_click_rate"], collide=us["collide"],
                            best_rival_exp_share=max(rv) if rv else 0.0, policy_s=round(el, 2),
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
    cw = [w for w in worlds if w.startswith("h2_")]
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
    open(out_md, "w").write("\n".join(L) + "\n")
    return chosen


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
    ap.add_argument("--worlds", default=",".join(WORLDS))
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--report-only", action="store_true")
    x = ap.parse_args()
    os.makedirs(os.path.join(x.out, "jobs"), exist_ok=True)
    cfg = dict(users=x.users, items=x.items, n_req=x.n_req, n_rounds=x.rounds, threads=x.threads)
    worlds = [w for w in x.worlds.split(",") if w]
    pols = [p for p in x.policies.split(",") if p]
    bad = [w for w in worlds if w not in WORLDS] + [p for p in pols if p not in POLICIES]
    if bad:
        raise SystemExit(f"unknown worlds/policies {bad}")
    seeds = [int(s) for s in x.seeds.split(",")]
    tag = f"u{x.users}_i{x.items}_n{x.n_req}_r{x.rounds}"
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
        with ProcessPoolExecutor(x.workers) as ex:
            futs = {ex.submit(run_job, j): j for j in jobs}
            for k, fu in enumerate(as_completed(futs)):
                w, s = futs[fu][:2]
                res = pl.DataFrame(fu.result())
                p = os.path.join(x.out, "jobs", f"{w}_s{s}_{tag}.parquet")
                if os.path.exists(p):
                    old = pl.read_parquet(p)
                    res = pl.concat([old.filter(~pl.col("policy").is_in(pols)), res])
                res.write_parquet(p)
                print(f"  done {k + 1}/{len(jobs)} {w} s{s} ({time.time() - t0:.0f}s)", flush=True)
    parts = [pl.read_parquet(os.path.join(x.out, "jobs", f)) for f in sorted(os.listdir(os.path.join(x.out, "jobs")))
             if f.endswith(f"_{tag}.parquet")]
    rows = pl.concat(parts).filter(pl.col("world").is_in(worlds) & pl.col("policy").is_in(pols)
                                   & pl.col("seed").is_in(seeds))
    rows.write_parquet(os.path.join(x.out, "rows.parquet"))
    chosen = report(rows, os.path.join(HERE, "SWEEP_PREREG.md"), os.path.join(x.out, "SWEEP.md"),
                    f"Grid: {x.users} users, {x.items} items, {x.n_req} requests/round, {x.rounds} rounds.")
    print(open(os.path.join(x.out, "SWEEP.md")).read())
    print(f"chosen default: {chosen}; rows {rows.height} -> {x.out}/rows.parquet")


if __name__ == "__main__":
    main()
