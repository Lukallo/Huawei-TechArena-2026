#!/usr/bin/env python3
"""Parity: solution.py's maskx / mask / laneA policy code vs the market sweep it was ported from
(phase2/market/sweep.py make_policy "laneA_maskx" / "laneA_mask" / "laneA", branch marsellus/fullcredit 9aaaa34c).

  python venue/solution/test_parity_maskx.py --ref REF_DIR [--users 1500 --items 600 --n-req 600 --rounds 4]

REF_DIR = git archive 9aaaa34c phase2 toolkit rehearsal | tar -x -C REF_DIR. Laptop/box only.
One lane A model is fitted with the REFERENCE code (lanea_lib.fit), exported natively (venue_offer.export_native) and
loaded back (load_native) for the venue side. Grid F worlds (collision full, release=all, so rival rows are in our
feedback): F_U1_bots and F_U1_twin. Per round the REFERENCE policy's offers drive the market, so both sides see the
same released feedback; the venue side reads it through solution.normalize_feedback (its column map: request_id,
user_id, item_id, response, agent), own_and_rival, policy_rejections and policy_rank (k=50, every item valid).
Pass: >= 99% identical offers per (world, policy). Also printed: how many rows maskx changes vs plain laneA (so the
parity is not vacuous).
"""
import argparse
import copy
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--users", type=int, default=1500)
    ap.add_argument("--items", type=int, default=600)
    ap.add_argument("--n-req", type=int, default=600)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--worlds", default="F_U1_bots,F_U1_twin")
    a = ap.parse_args()
    ref = os.path.abspath(a.ref)
    sys.path[:0] = [os.path.join(ref, "phase2", "market"), os.path.join(ref, "phase2", "market", "agents"),
                    os.path.join(ref, "phase2", "market", "agents", "stateless"), ref,
                    os.path.join(ref, "phase2", "offer")]
    os.environ["TK_REPO"] = ref
    import polars as pl
    import sweep
    import sim
    import lanea_lib as la
    from rivals import Stats, RIVAL_LATENCY
    import offer as ref_offer
    assert os.path.dirname(os.path.abspath(ref_offer.__file__)).startswith(ref)
    sys.path[:0] = [HERE, os.path.join(REPO, "venue", "agents")]
    import solution as S
    import venue_offer as vo
    tmp = tempfile.mkdtemp(prefix="parity_maskx_", dir=os.environ.get("TMPDIR"))
    ok_all = True
    for world in a.worlds.split(","):
        gen, v3, rivals, release = sweep.WORLDS[world]
        assert release == "all", f"{world}: release {release}, maskx needs release=all"
        w0, hist = sim.World.generate(a.users, a.items, a.seed, **gen, v3=dict(v3))
        m = la.fit(hist, w0.n_items)
        d = os.path.join(tmp, world)
        os.makedirs(d)
        vo.export_native(m, d)
        m2 = vo.load_native(d)
        stats = Stats(hist, w0.n_items)
        for pol, ref_name in (("maskx", "laneA_maskx"), ("mask", "laneA_mask"), ("laneA", "laneA")):
            w = copy.deepcopy(w0)
            ctx = dict(hist=hist, n_items=lambda: w.n_items, laneA=lambda: m, value=lambda: None)
            f = sweep.make_policy(ref_name, ctx)
            fbs = {}
            same = tot = changed = masked_rows = 0
            for r in range(1, a.rounds + 1):
                req = sim.make_requests(w, r, a.n_req, a.seed, sim.t_end_of(w) + (r - 1) * sim.DAY)
                fb_us = pl.concat(fbs["us"]) if fbs.get("us") else sim.empty_feedback()
                items = np.asarray(f(req, fb_us, r)[0], np.int64)
                # venue side
                hs = la.interface_hists(req)
                cand = m2.candidates(hs, 50)
                p = np.asarray(m2.score(hs, cand), np.float64)
                users = [str(q["user_id"]) for q in req]
                rej = {}
                if fb_us.height:
                    fbn = S.normalize_feedback(fb_us)[0]
                    own, riv = S.own_and_rival(fbn, "self")
                    rej = {u: {int(i) for i in s} for u, s in S.policy_rejections(pol, own, riv).items()}
                c2, p2 = S.policy_rank(cand, p, users, rej)
                mine = c2[:, 0]
                plain = S.policy_rank(cand, p, users, {})[0][:, 0]
                same += int((mine == items).sum())
                tot += len(items)
                changed += int((mine != plain).sum())
                masked_rows += sum(1 for u in users if rej.get(u))
                riv_off = sim.rival_offers(rivals, stats, req, lambda rn: pl.concat(fbs[rn]) if fbs.get(rn)
                                           else sim.empty_feedback(), a.seed, r)
                offers = {"us": items, **riv_off}
                meta = {k: [(None, None, None)] * len(req) for k in offers}
                lat = {"us": 2.0, **{f"rival_{chr(65 + k)}": RIVAL_LATENCY.get(rv, 1.0) for k, rv in enumerate(rivals)}}
                _, _, released = sim.market_step(w, req, offers, meta, a.seed, r, release, latency=lat)
                for k, v in released.items():
                    fbs.setdefault(k, []).append(v)
            rate = same / max(tot, 1)
            ok = rate >= 0.99
            ok_all &= ok
            print(f"{'PASS' if ok else 'FAIL'} {world:10s} {pol:6s} identical {same}/{tot} = {rate:.4f}; rows with a "
                  f"mask {masked_rows}, offers changed vs plain laneA {changed}", flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    print("PARITY " + ("PASS" if ok_all else "FAIL"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
