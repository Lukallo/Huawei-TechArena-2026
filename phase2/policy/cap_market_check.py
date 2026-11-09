#!/usr/bin/env python3
"""Does a per-item cap on our offers raise our share? Lane A's best item vs lane A + solver.policy(cap) in the
practice market (needs a `marsellus/market-v3` checkout). 4 rounds, in process, paired (same world, users, rivals and
noise for every policy; they differ only through our offers), the same loop as market-v3's sweep.py.

    python phase2/policy/cap_market_check.py --market-repo PATH [--worlds base,B_crowd_bots,B_crowd_clones,h2_twin]
           [--seeds 0,1,2] [--shares 0.005,0.01,0.02,0.05] [--users 2000 --items 1000 --n-req 1000] [--out DIR]

Reported: mean expected share over the 4 rounds per world x policy, the paired difference vs uncapped lane A (mean
and per seed), and how many distinct items each policy offered.
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import solver  # noqa: E402

BOTS, CLONES, V2 = ["popular", "topscore", "coclick"], ["clone1", "clone2"], ["popular", "recent", "coclick"]
WORLDS = {
    "base": ({}, {}, V2),
    "B_crowd_bots": ({}, dict(crowding=0.5), BOTS),
    "B_crowd_clones": ({}, dict(crowding=0.5), CLONES),
    "h2_twin": ({}, {}, ["clone0", "clone1"]),
    "h2_clones": ({}, {}, CLONES),
}


def run(world, seed, shares, a):
    import polars as pl
    import sim
    import lanea_lib as la
    from rivals import Stats
    gen, v3, rivals = WORLDS[world]
    t0 = time.time()
    w0, hist = sim.World.generate(a.users, a.items, seed, **gen, v3=dict(v3))
    m = la.fit(hist, w0.n_items)
    stats = Stats(hist, w0.n_items)
    pols = ["laneA"] + [f"cap{s:g}" for s in shares]
    out = []
    for pol in pols:
        w = copy.deepcopy(w0)
        fbs = {}
        for r in range(1, 5):
            if not w.is_v2:
                w.advance(r, seed)
            req = sim.make_requests(w, r, a.n_req, seed, sim.T0 + 7 * sim.DAY + (r - 1) * sim.DAY)
            n = len(req)
            empty = sim.empty_feedback(bool(w.opt("typed")), w.opt("session_len") > 1)
            cand, p = la.ranked(m, req, 50)
            t = time.time()
            if pol == "laneA":
                items = la.pick_rank(cand, p, 0)
            else:
                share = float(pol[3:])
                items, info = solver.policy(p, cand, None, cap=solver.cap_from_share(n, share), return_info=True)
                items = np.where(items >= 0, items, la.pick_rank(cand, p, 0))
            el = time.time() - t
            riv = sim.rival_offers(rivals, stats, req, lambda rn: pl.concat(fbs[rn]) if fbs.get(rn) else empty, seed, r)
            offers = {"us": np.asarray(items, np.int64), **riv}
            meta = {k: [(None, None, None)] * n for k in offers}
            rows, _, released = sim.market_step(w, req, offers, meta, seed, r, "own")
            for k, v in released.items():
                fbs.setdefault(k, []).append(v)
            out.append(dict(world=world, seed=seed, policy=pol, round=r, exp_share=rows["us"]["exp_share"],
                            share=rows["us"]["share"], collide=rows["us"]["collide"],
                            distinct=int(len(np.unique(items))), policy_s=round(el, 3)))
    print(f"[cap] {world} seed {seed}: {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    return out


def report(rows):
    import polars as pl
    df = pl.DataFrame(rows)
    v = df.group_by("world", "seed", "policy").agg(pl.col("exp_share").mean(), pl.col("distinct").mean(),
                                                   pl.col("collide").mean())
    pols = list(dict.fromkeys(df["policy"].to_list()))
    L = ["| world | " + " | ".join(pols) + " |", "|---|" + "---|" * len(pols)]
    D = ["| world | " + " | ".join(f"{p} − laneA (per seed)" for p in pols[1:]) + " |", "|---|" + "---|" * (len(pols) - 1)]
    for wd in dict.fromkeys(df["world"].to_list()):
        g = v.filter(pl.col("world") == wd)
        cell = []
        for p in pols:
            h = g.filter(pl.col("policy") == p)
            cell.append(f"{h['exp_share'].mean():.4f} ({h['distinct'].mean():.0f} items, collide {h['collide'].mean():.2f})")
        L.append(f"| {wd} | " + " | ".join(cell) + " |")
        base = {s: x for s, x in g.filter(pl.col("policy") == "laneA").select("seed", "exp_share").iter_rows()}
        dd = []
        for p in pols[1:]:
            ds = [x - base[s] for s, x in g.filter(pl.col("policy") == p).sort("seed").select("seed", "exp_share").iter_rows()]
            dd.append(f"{np.mean(ds):+.4f} ({', '.join(f'{d:+.3f}' for d in ds)})")
        D.append(f"| {wd} | " + " | ".join(dd) + " |")
    return ("Mean expected share over 4 rounds (seeds pooled); in brackets: distinct items offered per round, share "
            "of our offers that collide with a rival.\n\n" + "\n".join(L) + "\n\nPaired difference vs uncapped lane A:\n\n"
            + "\n".join(D)), df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--market-repo", required=True)
    ap.add_argument("--worlds", default="base,B_crowd_bots,B_crowd_clones,h2_twin")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--shares", default="0.005,0.01,0.02,0.05")
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--items", type=int, default=1000)
    ap.add_argument("--n-req", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    repo = os.path.abspath(a.market_repo)
    mk = os.path.join(repo, "phase2", "market")
    sys.path[:0] = [repo, os.path.join(repo, "phase2", "offer"), mk, os.path.join(mk, "agents"),
                    os.path.join(mk, "agents", "stateless")]
    shares = [float(x) for x in a.shares.split(",")]
    rows = []
    for wd in a.worlds.split(","):
        for s in [int(x) for x in a.seeds.split(",")]:
            rows += run(wd, s, shares, a)
    md, df = report(rows)
    print(md)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        df.write_parquet(os.path.join(a.out, "cap_rows.parquet"))
        open(os.path.join(a.out, "CAP.md"), "w").write(md + "\n")


if __name__ == "__main__":
    main()
