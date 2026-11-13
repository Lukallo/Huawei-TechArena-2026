#!/usr/bin/env python3
"""Build and inference time of lane A (target click) vs lane A choice (target choice) on CPU (part 6, PR #61).

  python phase2/market/bench_choice.py [--users 20000 --items 5000 --rows 100000,1000000 --threads 4]

Fit = OfferModel.fit on a sim history (same code path as the sweep). Inference = candidates (shared: the candidate
generator does not depend on the target) + score of the same candidate matrix, on request rows tiled from one round
of requests (the per-row cost does not depend on the user). Prints one line per (model, rows).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "agents")]
from threadcap import cap_threads  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", type=int, default=20000)
    ap.add_argument("--items", type=int, default=5000)
    ap.add_argument("--rows", default="100000,1000000")
    ap.add_argument("--threads", type=int, default=4)
    x = ap.parse_args()
    cap_threads(x.threads)
    import numpy as np
    import sim
    import lanea_lib as la
    w, hist = sim.World.generate(x.users, x.items, 0)
    print(f"history rows {hist.height:,}, users {x.users}, items {x.items}, threads {x.threads}", flush=True)
    models = {}
    for name, kw in (("laneA", {}), ("laneA_choice", dict(target="choice"))):
        t = time.time()
        models[name] = la.fit(hist, w.n_items, **kw)
        print(f"BUILD {name}: {time.time() - t:.1f} s, best_iter {models[name].gbdt[2]}", flush=True)
    req0 = sim.make_requests(w, 1, min(10000, x.users), 0, sim.t_end_of(w))
    for n in [int(s) for s in x.rows.split(",")]:
        req = [req0[i % len(req0)] for i in range(n)]
        hs = la.interface_hists(req)
        m0 = models["laneA"]
        t = time.time()
        cand = np.concatenate([m0.candidates(hs[s:s + 50000], 50) for s in range(0, n, 50000)])
        tc = time.time() - t
        for name, m in models.items():
            t = time.time()
            for s in range(0, n, 50000):
                m.score(hs[s:s + 50000], cand[s:s + 50000])
            ts = time.time() - t
            print(f"INFER {name} rows {n:,}: candidates {tc:.1f} s + score {ts:.1f} s = {tc + ts:.1f} s", flush=True)


if __name__ == "__main__":
    main()
