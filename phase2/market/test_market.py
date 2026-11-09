#!/usr/bin/env python3
"""End-to-end tests of marketplace v2 (sim.py + run_round.py + agents). Takes ~1-2 minutes.

  python phase2/market/test_market.py [--tmp DIR] [--synth SYNTH_DIR]

Checks: the MNL sampler matches its probabilities; a 4-round market with our 3 agents; slow (KILL@limit, partial
rows count, a cut last line does not), garbage, off-catalogue/duplicate/unknown-user, crashing and stray-child agents;
retry semantics and paired (common random number) re-runs; round order guards; release='all'; dry run; --from-synth.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim  # noqa: E402

AG, TS = os.path.join(HERE, "agents"), os.path.join(HERE, "tests")
OK, FAIL = [], []


def check(name, cond, info=""):
    (OK if cond else FAIL).append(name)
    print(f"{'PASS' if cond else 'FAIL'}  {name}  {info}")


def rows(res):
    return {r["agent"]: r for r in res}


def cli(*args):
    return subprocess.run([sys.executable, os.path.join(HERE, "run_round.py"), *args], capture_output=True, text=True)


def harness_kill_tests(kill):
    """eval_policies.report: a policy killed at --limit scores its fallback offers, so every table / paired-diff /
    rival row of it says INVALID and it is never ranked. The status string is the one sim wrote for the slow agent."""
    import eval_policies as ep
    seeds, pols = [0, 1], ["baseline", "fast", "killed"]
    rows = []
    for p, s, r in [(p, s, r) for p in pols for s in seeds for r in range(1, 5)]:
        es = {"baseline": 0.30, "fast": 0.35, "killed": 0.60}[p] + 0.01 * s    # the fallback would top the table
        status = kill if (p == "killed" and s == 1 and r == 3) else "ok"         # one killed run is enough
        rows += [(p, s, r, "us", es, es, status), (p, s, r, "rival_A", 0.2, 0.2, "ok")]
    out = ep.report(rows, pols, seeds)
    txt = "\n".join(out)
    kl = [ln for ln in out if "killed" in ln]
    check("eval_policies: killed run detected from sim's own status", ep.killed_policies(rows) == {"killed"}, kill)
    check("eval_policies: every row of a killed policy says INVALID, no share printed",
          len(kl) == 4 and all(ep.INVALID in ln for ln in kl) and "0.60" not in txt and "0.61" not in txt,
          " | ".join(kl))
    rank = next(ln for ln in out if ln.startswith("ranking"))
    check("eval_policies: killed policy excluded from the ranking", rank.split(";")[0].count("killed") == 0
          and rank.index("fast") < rank.index("baseline") and "excluded" in rank, rank)
    check("eval_policies: valid rows unchanged", any(ln.startswith("paired diff fast - baseline: per seed")
                                                     and "+0.0500" in ln for ln in out))
    out2 = ep.report(rows, ["killed", "baseline", "fast"], seeds)   # killed policy as the paired baseline
    pd = [ln for ln in out2 if ln.startswith("paired diff")]
    check("eval_policies: killed baseline -> every paired diff INVALID", len(pd) == 2 and
          all(ep.INVALID in ln for ln in pd), " | ".join(pd))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tmp", default=None)
    ap.add_argument("--synth", default=None, help="a make_synth.py folder (default: build a small one)")
    a = ap.parse_args()
    tmp = a.tmp or tempfile.mkdtemp(prefix="market_test_")
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)

    # 1. sampler: empirical choice frequencies vs MNL probabilities
    w, _ = sim.World.generate(300, 200, 1)
    users = np.arange(60)
    offers = np.random.default_rng(0).integers(-1, 200, (60, 4))
    offers[:, 1] = offers[:, 0]
    cnt = np.zeros((60, 4))
    for s in range(2000):
        ch, p, own = w.choose(users, offers, s, 1)
        cnt += (ch[:, None] == offers) & (offers >= 0)
    err = np.abs(cnt / 2000 - p).max()
    check("MNL sampler matches probabilities", err < 0.04, f"max abs err {err:.4f} (2000 draws)")
    check("duplicate offers share one item and split credit", bool((own[offers[:, 0] >= 0, 0] >= 2).all()))

    # 2. a 4-round market with our three agents + rivals, small and fast
    m = os.path.join(tmp, "m1")
    sim.init_market(m, seed=3, users=600, items=300, n_req=300, limit_s=30)
    subs = {"base": f"{AG}/baseline", "comp": f"{AG}/compete", "learn": f"{AG}/learner"}
    for r in range(1, 5):
        res = rows(sim.run_round(m, r, subs, verbose=False))
        ok = all(res[k]["status"] == "ok" and res[k]["n_offers"] == 300 and res[k]["n_invalid"] == 0 for k in subs)
        tot = sum(res[k]["share"] for k in res)
        check(f"round {r}: our 3 agents ok, 300/300 offers; shares sum to 1", ok and abs(tot - 1) < 0.02,
              " ".join(f"{k}={res[k]['exp_share']}" for k in res))
    fb = pl.read_parquet(os.path.join(m, "released", "learn", "r1.parquet"))
    check("release=own: only own rows, chosen_item hidden", set(fb["agent"]) == {"self"} and
          fb["chosen_item"].null_count() == fb.height and fb.height == 300)
    check("learner's propensity and tag come back in its feedback", fb["propensity"].null_count() == 0 and
          fb["tag"].null_count() == 0, f"propensity range {fb['propensity'].min():.3f}..{fb['propensity'].max():.3f}")
    fb4 = pl.read_parquet(os.path.join(m, "round4", "feedback_learn.parquet"))
    check("round 4 input feedback = rounds 1-3", sorted(fb4["round"].unique().to_list()) == [1, 2, 3])
    check("round 5 refused", cli("round", "--market", m, "--round", "5", "--sub", f"x={AG}/baseline").returncode != 0)

    # 3. bad agents, round 1 of a fresh market, limit 4 s
    m2 = os.path.join(tmp, "m2")
    sim.init_market(m2, seed=4, users=600, items=300, n_req=200, limit_s=4)
    bad = {"slow": f"{TS}/slow", "garbage": f"{TS}/garbage", "offcat": f"{TS}/offcat", "crash": f"{TS}/crash",
           "stray": f"{TS}/stray", "base": f"{AG}/baseline"}
    t = time.time()
    res = rows(sim.run_round(m2, 1, bad, verbose=False))
    el = time.time() - t
    slow_status = res["slow"]["status"]          # the KILL@limit string sim writes (eval_policies tests reuse it)
    check("slow agent killed at the limit; its complete rows count, the cut line does not",
          res["slow"]["status"].startswith("KILL@limit") and res["slow"]["n_offers"] == 100
          and 3.9 <= res["slow"]["elapsed_s"] <= 6, f"{res['slow']['status']} {res['slow']['elapsed_s']}s "
                                                    f"offers {res['slow']['n_offers']}")
    check("garbage agent -> no valid offers, flagged", res["garbage"]["n_offers"] == 0 and
          res["garbage"]["status"].startswith("NO_VALID_OFFERS") and res["garbage"]["n_invalid"] >= 4,
          f"{res['garbage']['status']} invalid {res['garbage']['n_invalid']}")
    check("off-catalogue / negative / duplicate / unknown-user lines rejected, 10 valid kept",
          res["offcat"]["n_offers"] == 10 and res["offcat"]["n_invalid"] == 10 + 60 + 1,
          f"offers {res['offcat']['n_offers']} invalid {res['offcat']['n_invalid']}")
    check("crashing agent -> exit status, no offers", res["crash"]["status"] == "NO_VALID_OFFERS:exit1" and
          res["crash"]["credit"] == 0, res["crash"]["status"])
    time.sleep(4)          # the stray child would have overwritten the offers file 3 s after its parent exited
    stray_out = open(os.path.join(m2, "round1", "offers_stray.csv")).read()
    check("stray setsid'd child killed (offers file not overwritten later)", "late garbage" not in stray_out and
          "killed" in res["stray"]["status"] and res["stray"]["n_offers"] == 200, res["stray"]["status"])
    check("agents with no offer get zero credit; baseline unaffected", res["crash"]["click_rate"] == 0 and
          res["base"]["status"] == "ok", f"round wall time {el:.1f}s")
    lg = pl.read_parquet(os.path.join(m2, ".hidden", "log_r1.parquet"))
    off = lg.filter(pl.col("agent") == "offcat")
    check("invalid offers logged as no offer (-1)", int((off["item_id"] >= 0).sum()) == 10)

    # 4. retry: same requests, rival offers and noise -> identical result for an identical submission
    r1 = rows(sim.run_round(m2, 1, {"base": f"{AG}/baseline"}, retry=True, verbose=False))
    r2 = rows(sim.run_round(m2, 1, {"base": f"{AG}/baseline"}, retry=True, verbose=False))
    same = all(r1[k]["credit"] == r2[k]["credit"] for k in r1)
    check("retry is paired (identical sub -> identical credits for everyone)", same)
    lines = [x for x in open(os.path.join(m2, "results.tsv")).read().splitlines()[1:]]
    check("retry replaces the round's results lines", len(lines) == len(r2), f"{len(lines)} lines")
    check("re-running round 1 without --retry refused",
          cli("round", "--market", m2, "--round", "1", "--sub", f"base={AG}/baseline").returncode != 0)
    check("round 3 before round 2 refused",
          cli("round", "--market", m2, "--round", "3", "--sub", f"base={AG}/baseline").returncode != 0)
    p = cli("round", "--market", m2, "--round", "2", "--sub", f"base={AG}/baseline", "--sub", f"cl={AG}/compete")
    check("CLI round 2 runs (two of our subs)", p.returncode == 0 and "\tbase\tsub\tok" in p.stdout,
          p.stdout.splitlines()[-1] if p.stdout else p.stderr[-300:])
    check("retry of an older round refused once a later one ran",
          cli("round", "--market", m2, "--round", "1", "--retry", "--sub", f"base={AG}/baseline").returncode != 0)

    # 5. release='all' + rival estimation in the compete agent
    m3 = os.path.join(tmp, "m3")
    sim.init_market(m3, seed=5, users=600, items=300, n_req=300, release="all", limit_s=30)
    for r in (1, 2):
        sim.run_round(m3, r, {"comp": f"{AG}/compete", "learn": f"{AG}/learner"}, verbose=False)
    fb = pl.read_parquet(os.path.join(m3, "round2", "feedback_comp.parquet"))
    check("release=all: all agents' offers + chosen item; foreign propensities hidden",
          {"self", "learn", "rival_A", "rival_B", "rival_C"} <= set(fb["agent"]) and fb["chosen_item"].null_count() == 0
          and fb.filter(pl.col("agent") == "learn")["propensity"].null_count() == fb.filter(
              pl.col("agent") == "learn").height)
    log = open(os.path.join(m3, "round2", "comp.log")).read()
    check("compete agent estimates rival rates from release=all", "(estimated)" in log, log.strip()[-160:])

    # 6. dry run (no state change) and CLI init/status
    p = cli("dry", "--market", m3, "--sub", f"{AG}/compete")
    check("dry run ok", p.returncode == 0 and "status ok" in p.stdout and "valid offers 300/300" in p.stdout,
          p.stdout.strip())
    p = cli("dry", "--market", m3, "--sub", f"{TS}/slow", "--limit", "2")
    check("dry run reports a timeout", "KILL@limit" in p.stdout, p.stdout.strip())
    p = cli("status", "--market", m3)
    check("status prints results", p.returncode == 0 and len(p.stdout.splitlines()) == 1 + 2 * 5)
    harness_kill_tests(slow_status)

    # 7. --from-synth (a make_synth.py folder)
    sd = a.synth
    if sd is None:
        sd = os.path.join(tmp, "synth")
        subprocess.run([sys.executable, os.path.join(HERE, "..", "..", "make_synth.py"), "--out", sd, "--users", "400",
                        "--items", "300", "--seed", "1"], check=True, capture_output=True)
    p = cli("init", "--market", os.path.join(tmp, "m4"), "--from-synth", sd, "--n-req", "200")
    check("init --from-synth", p.returncode == 0, p.stdout.strip() or p.stderr[-300:])
    if p.returncode == 0:
        res = rows(sim.run_round(os.path.join(tmp, "m4"), 1, {"comp": f"{AG}/compete"}, verbose=False))
        check("round on the make_synth world", res["comp"]["status"] == "ok" and res["comp"]["n_offers"] == 200,
              f"exp_share {res['comp']['exp_share']}")
        req = sim.read_requests(os.path.join(tmp, "m4", "round1", "requests.jsonl"))
        check("make_synth warm-up clicks reach request histories",
              np.mean([len(q["history_item_ids"]) > 0 for q in req]) > 0.5)

    print(f"\n{len(OK)} passed, {len(FAIL)} failed" + (f": {FAIL}" if FAIL else "") + f"  (files in {tmp})")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()
