"""Exploratory: in market-v3's 'fastest wins' worlds, compare laneA_mask, baseline (re-offer last click = venue r1 --fast)
and pure recent popularity (= venue r0), with sweep.py's latencies (baseline 0.1, lane A policies 2.0; popular given 0.1)."""
import copy, os, sys, time
import numpy as np
MV = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(",")]; worlds = sys.argv[3].split(",")
mk = os.path.join(MV, "phase2", "market")
sys.path[:0] = [MV, os.path.join(MV, "phase2", "offer"), mk, os.path.join(mk, "agents"), os.path.join(mk, "agents", "stateless")]
import polars as pl, sim, sweep, lanea_lib as la
from rivals import Stats, RIVAL_LATENCY
out = []
for world in worlds:
    gen, v3, rivals, release = sweep.WORLDS[world]
    for seed in seeds:
        w0, hist = sim.World.generate(2000, 1000, seed, **gen, v3=dict(v3))
        cache = {}
        def lane(): 
            if "m" not in cache: cache["m"] = la.fit(hist, w0.n_items)
            return cache["m"]
        stats = Stats(hist, w0.n_items)
        cl = hist.filter(pl.col("clicked") == 1)
        top = int(cl.filter(pl.col("timestamp") >= cl["timestamp"].max() - 2 * 86400)["item_id"].value_counts(sort=True)["item_id"][0])
        for pol, lat_us in (("laneA_mask", 2.0), ("baseline", 0.1), ("popular_r0", 0.1)):
            w = copy.deepcopy(w0); fbs = {}; shares = []
            f = None if pol == "popular_r0" else sweep.make_policy(pol, dict(hist=hist, n_items=lambda: w.n_items, laneA=lane, value=lambda: None))
            for r in range(1, 5):
                if not w.is_v2: w.advance(r, seed)
                req = sim.make_requests(w, r, 1000, seed, sim.T0 + 7 * sim.DAY + (r - 1) * sim.DAY)
                n = len(req)
                empty = sim.empty_feedback(bool(w.opt("typed")), w.opt("session_len") > 1)
                fb_us = pl.concat(fbs["us"]) if fbs.get("us") else empty
                items = np.full(n, top, np.int64) if f is None else np.asarray(f(req, fb_us, r)[0], np.int64)
                riv = sim.rival_offers(rivals, stats, req, lambda rn: pl.concat(fbs[rn]) if fbs.get(rn) else empty, seed, r)
                offers = {"us": items, **riv}
                meta = {k: [(None, None, None)] * n for k in offers}
                lat = {"us": lat_us, **{f"rival_{chr(65 + k)}": RIVAL_LATENCY.get(rv, 1.0) for k, rv in enumerate(rivals)}}
                rows, _, rel = sim.market_step(w, req, offers, meta, seed, r, release, latency=lat)
                for k, v in rel.items(): fbs.setdefault(k, []).append(v)
                shares.append(rows["us"]["exp_share"])
            out.append((world, seed, pol, float(np.mean(shares)), rows["us"]["collide"]))
            print(world, seed, pol, round(float(np.mean(shares)), 4), flush=True)
df = pl.DataFrame(out, schema=["world", "seed", "policy", "share", "collide_r4"], orient="row")
print(df.group_by("world", "policy").agg(pl.col("share").mean().round(4), pl.col("collide_r4").mean().round(2)).sort("world", "policy"))
