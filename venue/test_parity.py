#!/usr/bin/env python3
"""Parity: the venue `mask` / `mnlclone` / value bundles vs the market-v3 sweep code they were ported from.

  python venue/test_parity.py --ref MV3_DIR [--work DIR] [--users 1500 --items 600 --n-req 600 --seed 0 --rounds 4]

MV3_DIR = an unpacked market-v3 tree (git archive 6b5496a2 phase2 toolkit rehearsal | tar -x -C MV3_DIR). Laptop/box
only. One lane A model is fitted with the REFERENCE code (lanea_lib.fit); the venue bundle is assembled around that
same model (build.assemble_gbdt: native export) and run as a SUBPROCESS through its real agent.py, so the test covers
the port, the native model round trip, the anytime writer and the feedback reading. Per round (sim seed 0, 4 rounds,
rivals popular/recent/coclick, release=own), the reference offers drive the market so both see the same feedback:
  mask       venue bundle vs slearn.arm_picks(m, req, fb)[0]           (laneA_mask)       pass: >= 99% identical
  mask_baked the same, but the rejections are BAKED at build time (masked.npz) and the agent gets NO feedback
  mnlclone   venue bundle vs lanea_lib.pick_mnl_clone(ranked, 1.0)    (laneA_mnlclone)   pass: >= 99% identical
  value      round 1 only, random item values: venue mask+value vs lanea_lib.pick_weighted (laneA_w), >= 99%
Worlds: plain (v2) and typed (v3 skips come back as response 0 and must be masked too). Exit 0 iff all pass.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--work", default=os.path.join(os.environ.get("VENUE_WORK", os.path.expanduser("~/venue_work")),
                                                    "parity"))
    ap.add_argument("--users", type=int, default=1500)
    ap.add_argument("--items", type=int, default=600)
    ap.add_argument("--n-req", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=4)
    a = ap.parse_args()
    ref = os.path.abspath(a.ref)
    sys.path[:0] = [os.path.join(ref, "phase2", "market"), os.path.join(ref, "phase2", "market", "agents"),
                    os.path.join(ref, "phase2", "market", "agents", "stateless"), ref,
                    os.path.join(ref, "phase2", "offer")]
    os.environ["TK_REPO"] = ref
    import polars as pl
    import sim                      # reference (market-v3) modules first ...
    import lanea_lib as la
    import slearn
    from rivals import Stats
    import offer as ref_offer
    sys.path.insert(0, HERE)
    import build                    # ... then the venue builder (only assemble_gbdt is used)
    assert os.path.dirname(os.path.abspath(ref_offer.__file__)).startswith(ref)

    shutil.rmtree(a.work, ignore_errors=True)
    os.makedirs(a.work)
    ok_all = True
    for world, v3 in (("plain", None), ("typed", dict(typed=True))):
        t0 = time.time()
        w, hist = sim.World.generate(a.users, a.items, a.seed, v3=v3)
        m = la.fit(hist, w.n_items)
        wd = os.path.join(a.work, world)
        os.makedirs(wd)
        hp = os.path.join(wd, "history.parquet")
        hist.write_parquet(hp)
        top = hist.filter(pl.col("clicked") == 1)["item_id"].value_counts(sort=True)["item_id"].head(100).to_list()
        rng = np.random.default_rng(7)
        value = rng.lognormal(0, 0.7, w.n_items)
        subs = {}
        for name, pol, val in (("mask", "mask", None), ("mnlclone", "mnlclone", None), ("value", "mask", value)):
            d = os.path.join(wd, "sub_" + name)
            os.makedirs(d)
            cfg = {"k": 50, "policy": pol, "lam": 0.5, "calib": None, "value": "item_value.npy" if val is not None
                   else None, "chunk": 2000, "limit_s": 600, "margin": 0.15}
            build.assemble_gbdt(d, m, {"top": top, "window_days": 2.0}, cfg, val)
            subs[name] = d
        stats = Stats(hist, w.n_items)
        rivals = ["popular", "recent", "coclick"]
        fbs = {}
        empty = sim.empty_feedback(bool(w.opt("typed")), w.opt("session_len") > 1)
        for r in range(1, a.rounds + 1):
            if not w.is_v2:
                w.advance(r, a.seed)
            req = sim.make_requests(w, r, a.n_req, a.seed, sim.t_end_of(w) + (r - 1) * sim.DAY)
            fb = pl.concat(fbs["us"]) if fbs.get("us") else empty
            rq, fp = os.path.join(wd, f"req_r{r}.jsonl"), os.path.join(wd, f"fb_r{r}.parquet")
            sim.write_requests(rq, req)
            fb.write_parquet(fp)
            cand, p = la.ranked(m, req, 50)
            mask_ref = slearn.arm_picks(m, req, fb)[0]
            want = {"mask": mask_ref, "mask_baked": mask_ref, "mnlclone": la.pick_mnl_clone(cand, p, 1.0)}
            if r == 1:
                want["value"] = la.pick_weighted(cand, p, value)
            n_rej = int((fb["response"] == 0).sum()) if fb.height else 0
            # baked mode (the venue case): feedback read at BUILD time (build.read_feedback + venue_policy), written
            # into masked.npz; at inference the agent gets an EMPTY feedback file
            d = os.path.join(wd, f"sub_mask_baked_r{r}")
            os.makedirs(d)
            import venue_policy as vp
            rej = vp.rejections(build.read_feedback([fp])[0]) if fb.height else {}
            build.assemble_gbdt(d, m, {"top": top, "window_days": 2.0},
                                {"k": 50, "policy": "mask", "lam": 0.5, "calib": None, "value": None, "chunk": 2000,
                                 "limit_s": 600, "margin": 0.15}, None, rej)
            subs["mask_baked"] = d
            fp_empty = os.path.join(wd, "fb_empty.parquet")
            empty.write_parquet(fp_empty)
            for name, ref_items in want.items():
                out = os.path.join(wd, f"offers_{name}_r{r}.csv")
                env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "TK_REPO")}
                env["TIME_LIMIT_S"] = "600"
                res = subprocess.run([sys.executable, os.path.join(subs[name], "agent.py"), "--requests", rq,
                                      "--history", hp, "--feedback", fp_empty if name == "mask_baked" else fp,
                                      "--out", out], cwd=wd, env=env, capture_output=True, text=True)
                got = {}
                for line in open(out).read().splitlines()[1:]:
                    u, i = line.split(",")[:2]
                    got[int(u)] = int(i)
                users = [q["user_id"] for q in req]
                same = np.mean([got.get(u) == int(x) for u, x in zip(users, ref_items)])
                ok = res.returncode == 0 and same >= 0.99
                ok_all &= ok
                moved = float(np.mean(np.asarray(ref_items) != la.pick_rank(cand, p, 0)))   # non-trivial?
                print(f"{'PASS' if ok else 'FAIL'} {world:5s} round {r} {name:8s} identical {same:.4f} "
                      f"(reference differs from plain best for {moved:.1%}) "
                      f"({len(users)} requests, {n_rej} rejected/skipped rows in feedback)"
                      + ("" if res.returncode == 0 else f" agent exit {res.returncode}: {res.stdout[-300:]}"),
                      flush=True)
            offers = {"us": np.asarray(want["mask"], np.int64),
                      **sim.rival_offers(rivals, stats, req, lambda rn: pl.concat(fbs[rn]) if fbs.get(rn) else empty,
                                         a.seed, r)}
            meta = {k: [(None, None, None)] * len(req) for k in offers}
            _, _, released = sim.market_step(w, req, offers, meta, a.seed, r, "own")
            for k, v in released.items():
                fbs.setdefault(k, []).append(v)
        print(f"   {world}: {time.time() - t0:.0f}s", flush=True)
    print("PARITY PASS" if ok_all else "PARITY FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
