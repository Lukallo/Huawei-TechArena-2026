#!/usr/bin/env python3
"""Policy table: each of our policies alone against the rivals, 4 rounds, several seeds, through the real submission
contract (subprocess + time limit). Same seed = same world, requests' users, rival rng and user noise (paired).

  python phase2/market/eval_policies.py --out DIR [--seeds 0,1,2] [--release own] [--users 2000 --items 1000]
                                        [--from-synth DIR]   # a make_synth.py or phase2/data/adapters.py folder

Prints expected choice share per policy x round (mean over seeds, and the per-seed spread), plus realised shares.
Expected share = sum of MNL probabilities of our offers (credit split) / expected choices: lower noise than realised.
"""
import argparse
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from threadcap import cap_threads, early_threads  # noqa: E402  (stdlib only: before numpy / polars)

if __name__ == "__main__":                # parent only; spawned workers inherit the capped os.environ
    cap_threads(early_threads("1"))       # this process, its workers and every agent subprocess they start

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim  # noqa: E402

POLICIES = {   # name -> (folder, extra env)
    "baseline": ("agents/baseline", {}),
    "greedy(lam=0)": ("agents/compete", {"OFFER_LAM": "0", "OFFER_MODE": "penalty"}),
    "compete(lam=0.5)": ("agents/compete", {"OFFER_LAM": "0.5", "OFFER_MODE": "penalty"}),
    "compete(mnl)": ("agents/compete", {"OFFER_MODE": "mnl"}),
    "learner": ("agents/learner", {}),
    # market-v3 additions (subprocess agents, same contract): lane A GBDT best item, its 2nd-best, stateless learner
    "laneA": ("agents/laneA", {}),
    "laneA_2nd": ("agents/laneA", {"LANEA_RANK": "1"}),
    "stateless": ("agents/stateless", {}),
}


def one(job):
    pol, seed, a = job
    folder, env = POLICIES[pol]
    for k in [k for k in os.environ if k.startswith("OFFER_") or k == "LANEA_RANK"]:
        del os.environ[k]                       # a worker process runs several jobs: no knob may leak between them
    os.environ.update(env)
    md = os.path.join(a["out"], f"{pol.split('(')[0]}_{env.get('OFFER_MODE', '')}{env.get('OFFER_LAM', '')}"
                            f"{env.get('LANEA_RANK', '')}"
                            f"_s{seed}_{a['release']}")
    if not os.path.exists(os.path.join(md, ".hidden", "world_r4.pkl")):
        import shutil
        shutil.rmtree(md, ignore_errors=True)
        sim.init_market(md, seed, a["users"], a["items"], a["n_req"], release=a["release"], limit_s=a["limit"],
                        from_synth=a.get("from_synth"))
        for r in range(1, 5):
            sim.run_round(md, r, {"us": os.path.join(HERE, folder)}, verbose=False)
    out = []
    with open(os.path.join(md, "results.tsv")) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        for ln in f:
            row = dict(zip(hdr, ln.rstrip("\n").split("\t")))
            out.append((pol, seed, int(row["round"]), row["agent"], float(row["exp_share"]), float(row["share"]),
                        row["status"]))
    return out


INVALID = "INVALID (timed out → fallback)"


def killed_policies(rows):
    """Policies with any run of ours killed at the limit: their shares are the fallback offers written before the
    kill, not the policy's, so they are reported INVALID and never ranked."""
    return {x[0] for x in rows if x[3] == "us" and str(x[6]).startswith("KILL")}


def report(rows, pols, seeds):
    """Result rows (policy, seed, round, agent, exp_share, share, status) -> the printed table as a list of lines."""
    dead = killed_policies(rows)
    out = ["expected choice share of OUR agent (mean over seeds [min..max]); realised share in ()",
           f"{'policy':<18}" + "".join(f"{'round ' + str(r):>24}" for r in range(1, 5)) + f"{'mean':>10}"]
    means = {}
    for p in pols:
        if p in dead:
            n = sum(1 for x in rows if x[0] == p and x[3] == "us" and str(x[6]).startswith("KILL"))
            out.append(f"{p:<18}{INVALID}: {n} run(s) KILL@limit")
            continue
        line, allv = f"{p:<18}", []
        for r in range(1, 5):
            v = np.array([x[4] for x in rows if x[0] == p and x[2] == r and x[3] == "us"])
            rv = np.array([x[5] for x in rows if x[0] == p and x[2] == r and x[3] == "us"])
            allv.append(v.mean())
            line += f"{v.mean():>8.4f} [{v.min():.3f}..{v.max():.3f}] ({rv.mean():.3f})"
        means[p] = float(np.mean(allv))
        out.append(line + f"{means[p]:>10.4f}")
    # paired differences vs baseline, per seed (mean over rounds); a killed side makes the difference meaningless
    b0 = pols[0]
    for p in pols[1:]:
        if p in dead or b0 in dead:
            out.append(f"paired diff {p} - {b0}: {INVALID} ({', '.join(q for q in (p, b0) if q in dead)})")
            continue
        base = {s: np.mean([x[4] for x in rows if x[0] == b0 and x[1] == s and x[3] == "us"]) for s in seeds}
        d = [np.mean([x[4] for x in rows if x[0] == p and x[1] == s and x[3] == "us"]) - base[s] for s in seeds]
        out.append(f"paired diff {p} - {b0}: per seed {np.round(d, 4)} mean {np.mean(d):+.4f}")
    rank = sorted(means, key=lambda p: -means[p])
    out.append("ranking (valid policies only, by mean expected share): "
               + (" > ".join(f"{p} {means[p]:.4f}" for p in rank) or "none")
               + (f"; excluded as {INVALID}: {', '.join(p for p in pols if p in dead)}" if dead else ""))
    out.append("rival expected shares when facing each policy (mean over seeds and rounds):")
    for p in pols:
        if p in dead:
            out.append(f"  {p:<18}{INVALID}")
            continue
        riv = {}
        for x in rows:
            if x[0] == p and x[3] != "us":
                riv.setdefault(x[3], []).append(x[4])
        out.append(f"  {p:<18}" + "  ".join(f"{k} {np.mean(v):.4f}" for k, v in sorted(riv.items())))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--release", default="own", choices=["own", "all"])
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--items", type=int, default=1000)
    ap.add_argument("--n-req", type=int, default=1000)
    ap.add_argument("--limit", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--from-synth", default=None, help="world + history from this folder (same world for every seed)")
    ap.add_argument("--threads", type=int, default=1, help="threads per worker AND per agent: N_THREADS, OMP, MKL, "
                    "OPENBLAS, POLARS_MAX_THREADS, RAYON_NUM_THREADS (set before polars is imported)")
    a = ap.parse_args()
    cfg = dict(out=a.out, users=a.users, items=a.items, n_req=a.n_req, release=a.release, limit=a.limit,
               from_synth=os.path.abspath(a.from_synth) if a.from_synth else None)
    seeds = [int(s) for s in a.seeds.split(",")]
    pols = a.policies.split(",")
    jobs = [(p, s, cfg) for p in pols for s in seeds]
    cap_threads(a.threads)
    with ProcessPoolExecutor(a.workers, mp_context=mp.get_context("spawn")) as ex:   # spawn: fresh, capped imports
        rows = [r for res in ex.map(one, jobs) for r in res]
    bad = [r for r in rows if r[3] == "us" and r[6] != "ok"]
    print(f"release={a.release} seeds={seeds}; non-ok runs of ours: {bad or 'none'}")
    for ln in report(rows, pols, seeds):
        print(ln)


if __name__ == "__main__":
    main()
