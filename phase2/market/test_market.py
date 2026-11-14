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
    ap.add_argument("--v2-only", action="store_true", help="skip the v3 tests (sections 8-10)")
    a = ap.parse_args()
    import threadcap                   # agents started by the tests inherit these caps (shared boxes / CI)
    threadcap.cap_threads(os.environ.get("N_THREADS") or 2)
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

    if not a.v2_only:
        v3_tests(tmp)
    print(f"\n{len(OK)} passed, {len(FAIL)} failed" + (f": {FAIL}" if FAIL else "") + f"  (files in {tmp})")
    sys.exit(1 if FAIL else 0)


def v3_tests(tmp):
    """8. v3 world options; 9. clone rivals; 10. stateless learner replay from the released file alone."""
    # 8. v3: typed events, new items, drift, fatigue, sessions, popularity-bias quality, cold users
    w, _ = sim.World.generate(300, 200, 1)
    check("v3 default off: generated world is a v2 world", w.is_v2)
    m = os.path.join(tmp, "m5")
    v3 = dict(typed=True, new_items=20, new_boost=0.5, drift=0.2, fatigue=0.2, session_len=2)
    sim.init_market(m, seed=6, users=600, items=300, n_req=200, limit_s=60, rivals=("popular", "recent"),
                    pop_w=0.8, cold_frac=0.25, v3=v3)
    subs = {"base": f"{AG}/baseline", "sl": f"{AG}/stateless"}
    res1 = rows(sim.run_round(m, 1, subs, verbose=False))
    req = sim.read_requests(os.path.join(m, "round1", "requests.jsonl"))
    wl = sim.World.load(os.path.join(m, ".hidden", "world_r1.pkl"))
    cold_share = np.mean([wl.cold[q["user_id"]] for q in req])
    check("v3 cold users: request share = cold_frac", abs(cold_share - 0.25) < 0.01, f"{cold_share:.3f}")
    check("v3 new items: catalogue grew and is public", wl.n_items == 320 and
          pl.read_parquet(os.path.join(m, "public", "catalogue.parquet"))["first_round"].max() == 1)
    fb = pl.read_parquet(os.path.join(m, "released", "sl", "r1.parquet"))
    ev = set(fb["event"].to_list())
    check("v3 typed + sessions: event and step columns, response 1 only for play/replay",
          {"step", "event"} <= set(fb.columns) and fb["step"].n_unique() == 2 and ev <= {"none", "play", "replay", "skip"}
          and fb.filter(pl.col("response") == 1)["event"].is_in(["play", "replay"]).all()
          and fb.filter(pl.col("event") == "skip")["response"].sum() == 0, f"events {sorted(ev)}")
    lg = pl.read_parquet(os.path.join(m, ".hidden", "log_r1.parquet"))
    check("v3: some skips happen and earn nothing", (lg["event"] == "skip").sum() > 0)
    ok = all(res1[k]["status"] == "ok" and res1[k]["n_offers"] == 200 for k in subs)
    check("v3 round 1: baseline and stateless agents ok", ok, " ".join(f"{k}={res1[k]['exp_share']}" for k in res1))
    res1b = rows(sim.run_round(m, 1, subs, retry=True, verbose=False))
    check("v3 retry is paired (same credits for everyone)", all(res1[k]["credit"] == res1b[k]["credit"] for k in res1))
    wl0 = sim.World.load(os.path.join(m, ".hidden", "world_r0.pkl"))
    wl0.advance(1, 6)
    check("v3 drift moves tastes, keeps unit norm", np.allclose(np.linalg.norm(wl0.U, axis=1), 1) and
          not np.allclose(wl0.U, sim.World.load(os.path.join(m, ".hidden", "world_r0.pkl")).U))
    res2 = rows(sim.run_round(m, 2, subs, verbose=False))
    w2 = sim.World.load(os.path.join(m, ".hidden", "world_r2.pkl"))
    q2 = sim.read_requests(os.path.join(m, "round2", "requests.jsonl"))
    fn = os.path.join(tmp, "new_items_offers.csv")
    with open(fn, "w") as f:
        f.write(f"{q2[0]['user_id']},{w2.n_items - 1}\n{q2[1]['user_id']},{w2.n_items}\n")
    got, bad = sim.parse_offers(fn, {q["user_id"] for q in q2}, w2.n_items)
    check("v3 round 2 ok; a round-2 new item is a valid offer, one past the catalogue is not",
          res2["sl"]["status"] == "ok" and res2["base"]["n_invalid"] == 0 and len(got) == 1 and bad == 1
          and w2.n_items == 340, f"catalogue {w2.n_items}")

    # 10. stateless learner: round-2/3 code rebuilds round-1/2 arms and propensities from the released file alone
    sys.path[:0] = [os.path.join(AG, "stateless"), AG]
    import slearn
    sim.run_round(m, 3, subs, verbose=False)
    for upto in (2, 3):
        rel = pl.concat([pl.read_parquet(os.path.join(m, "released", "sl", f"r{r}.parquet")) for r in range(1, upto)])
        echoed_arm = np.array([int(t) for t in rel["tag"].to_list()])
        echoed_p = rel["propensity"].to_numpy()
        bare = rel.drop("propensity", "tag")                 # what a venue that echoes nothing would give us
        arm, prop, _, _, probs = slearn.replay(bare)
        check(f"stateless learner: round-{upto} replay reproduces rounds 1..{upto - 1} arms and propensities exactly",
              len(arm) == rel.height and (arm == echoed_arm).all() and np.allclose(prop, echoed_p, rtol=1e-5, atol=0),
              f"{rel.height} rows, arm counts {np.bincount(arm, minlength=5).tolist()}, round-{upto} probs "
              f"{np.round(probs[upto], 3).tolist()}")
    log3 = pl.read_parquet(os.path.join(m, ".hidden", "log_r3.parquet")).filter(
        (pl.col("agent") == "sl") & (pl.col("step") == 0))
    rel3 = pl.concat([pl.read_parquet(os.path.join(m, "released", "sl", f"r{r}.parquet")) for r in (1, 2)])
    p3 = slearn.replay(rel3.drop("propensity", "tag"))[4][3]
    got = slearn.assign(3, log3["user_id"].to_numpy(), p3, slearn.CFG["salt"])
    check("stateless learner: round-3 offers' propensities = replayed round-3 probabilities",
          np.allclose(got[1], log3["propensity"].to_numpy(), rtol=1e-5) and
          (got[0] == np.array([int(t) for t in log3["tag"].to_list()])).all())

    # 11. extension: user models, collision rules, values, offer fatigue, crowding, position bonus (in process)
    def step(v3x, offers_fn, value_sigma=0.0, lat=None):
        wx, _ = sim.World.generate(300, 120, 2, v3=dict(v3x, item_value_sigma=value_sigma))
        req = sim.make_requests(wx, 1, 150, 2, sim.T0 + 7 * sim.DAY)
        offs = offers_fn(req)
        meta = {k: [(None, None, None)] * len(req) for k in offs}
        return wx, req, sim.market_step(wx, req, offs, meta, 2, 1, "own", latency=lat)

    dup = lambda req: {"a": np.arange(len(req)) % 100, "b": np.arange(len(req)) % 100,          # noqa: E731
                       "c": (np.arange(len(req)) * 7 + 3) % 120}
    wx, req, (rw, lg, _) = step(dict(choice_model="hard"), dup)
    pi = lg["p_item"].to_numpy()
    check("U2 hard: p_item is 0/1 and the chosen item is the best offer above c_u",
          set(np.unique(pi)) <= {0.0, 1.0} and (lg.filter(pl.col("p_item") == 1)["item_id"] ==
                                                 lg.filter(pl.col("p_item") == 1)["chosen_item"]).all())
    wx, req, (rw, lg, _) = step(dict(choice_model="threshold"), dup)
    tot = lg.filter(pl.col("agent") != "b").group_by("request_id").agg(pl.col("p_item").sum())["p_item"].to_numpy()
    check("U3 threshold: probabilities over distinct items sum to 1 or 0", np.all(np.isclose(tot, 1) | np.isclose(tot, 0)))
    for rule, want in (("none", 0.0), ("first", None), ("fastest", None)):
        wx, req, (rw, lg, _) = step(dict(collision=rule), dup, lat={"a": 1.0, "b": 0.5, "c": 1.0})
        cw = lg.filter(pl.col("agent").is_in(["a", "b"])).group_by("request_id").agg(pl.col("credit_w").sum())
        if rule == "none":
            check("collision none: a duplicated item earns nobody anything",
                  rw["a"]["credit"] == 0 and rw["b"]["credit"] == 0 and (cw["credit_w"] == 0).all())
        elif rule == "first":
            check("collision first: exactly one of two duplicate offerers is credited, by the logged listing order",
                  (cw["credit_w"] == 1).all() and 0 < rw["a"]["credit"] and 0 < rw["b"]["credit"])
        else:
            check("collision fastest: the faster duplicate offerer (b) takes all the credit",
                  rw["a"]["credit"] == 0 and rw["b"]["credit"] > 0)
    # full credit (organisers' Phase 2 rule, 13 Nov): every offerer of the chosen item gets credit 1; the score is
    # cond_share = mean over rows of P(our item chosen | a click), expected values over the distinct pooled items
    wx, req, (rw, lg, _) = step(dict(collision="full"), dup)
    cw = lg.filter(pl.col("agent").is_in(["a", "b"]))["credit_w"]
    check("collision full: every duplicate offerer is credited in full (no split)",
          (cw == 1).all() and rw["a"]["credit"] == rw["b"]["credit"] > 0 and
          rw["a"]["cond_share"] == rw["b"]["cond_share"])
    pa_ = lg.filter(pl.col("agent") == "a").sort("request_id")["p_item"].to_numpy()
    pc_ = lg.filter(pl.col("agent") == "c").sort("request_id")["p_item"].to_numpy()
    ia = lg.filter(pl.col("agent") == "a").sort("request_id")["item_id"].to_numpy()
    ic = lg.filter(pl.col("agent") == "c").sort("request_id")["item_id"].to_numpy()
    den = pa_ + np.where(ic != ia, pc_, 0.0)                     # expected clicks over the DISTINCT pooled items
    want = float(np.where(den > 0, pa_ / np.maximum(den, 1e-12), 0).mean())
    check("collision full: cond_share = mean over rows of p(ours) / p(any click), no-click mass excluded",
          np.isclose(rw["a"]["cond_share"], want, atol=1e-4) and rw["a"]["cond_share"] > rw["a"]["exp_click_rate"],
          f"{rw['a']['cond_share']} vs {want:.5f}")
    solo = lambda req: {"a": np.arange(len(req)) % 100, "b": np.full(len(req), -1),          # noqa: E731
                        "c": (np.arange(len(req)) * 7 + 3) % 120}
    _, _, (rs, _, _) = step(dict(collision="full"), solo)
    check("collision full: a duplicate does not dilute (a's cond_share with b duplicating == with b silent)",
          np.isclose(rs["a"]["cond_share"], rw["a"]["cond_share"], atol=1e-9))
    alone = lambda req: {"a": np.arange(len(req)) % 100, "b": np.full(len(req), -1), "c": np.full(len(req), -1)}  # noqa
    _, _, (r1_, _, _) = step(dict(collision="full"), alone)
    check("collision full: a lone offerer has cond_share 1 (conditional on a click)", r1_["a"]["cond_share"] == 1.0)
    _, _, (rsp, _, _) = step(dict(collision="split"), dup)
    check("cond_share under split: a duplicate halves the credit", np.isclose(rsp["a"]["cond_share"],
                                                                               rw["a"]["cond_share"] / 2, atol=1e-4))
    wx, req, (rw, lg, _) = step({}, dup, value_sigma=0.7)
    chf = lg.filter((pl.col("agent") == "c") & (pl.col("chosen_item") == pl.col("item_id")))
    want = float((wx.value[chf["item_id"].to_numpy()] / chf["owners"].to_numpy()).sum())
    check("item values: credit is value-weighted", np.isclose(rw["c"]["credit"], want, atol=0.01)
          and "value" in sim.catalogue_frame(wx).columns)
    wx, req, _ = step(dict(offer_fatigue=0.3), dup)
    u0 = req[0]["user_id"]
    check("offer fatigue: offers are counted per user", wx.offered[u0].get(0, 0) == 1)
    wx, req, (rw, lg, _) = step(dict(pos_bonus=0.5), dup)
    check("position bonus: listing order is logged", "list_pos" in lg.columns and lg["list_pos"].max() == 2)
    wa, _ = sim.World.generate(300, 120, 2, v3=dict(crowding=0.5))
    wb, _ = sim.World.generate(300, 120, 2)
    rq = sim.make_requests(wa, 1, 150, 2, sim.T0 + 7 * sim.DAY)
    us = np.array([q["user_id"] for q in rq])
    O = np.stack([np.zeros(len(rq), np.int64), np.arange(len(rq)) % 120], 1)    # item 0 pushed to everyone
    pa = wa.respond(us, O, 2, 1, np.zeros(len(rq), np.int64))["p_item"][0, :, 0].mean()
    pb = wb.respond(us, O, 2, 1, np.zeros(len(rq), np.int64))["p_item"][0, :, 0].mean()
    check("crowding: an item pushed to everyone loses appeal", pa < pb, f"{pa:.3f} < {pb:.3f}")

    for hd in (2, 14):          # review 9 Nov: requests used to start at T0 + 7 d whatever the history length
        wh, hh = sim.World.generate(300, 120, 2, hist_days=hd)
        rq = sim.make_requests(wh, 1, 100, 2, sim.t_end_of(wh))
        last_hist = int(hh["timestamp"].max())
        ok = all(max(q["history_timestamps"], default=0) < q["timestamp"] for q in rq)
        check(f"hist_days={hd}: round 1 starts at the end of the history; no future clicks in request histories",
              ok and sim.t_end_of(wh) - last_hist < sim.DAY and sim.t_end_of(wh) == sim.T0 + hd * sim.DAY)

    # 12. thread caps (muthur 9 Nov: 134 threads per sweep worker): a spawned worker obeys threadcap.cap_threads
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    import threadcap
    import sweep
    saved = {k: os.environ.get(k) for k in threadcap.THREAD_VARS + (threadcap.JEMALLOC[0],)}
    try:
        res_t = {}
        for n in (None, 1):
            if n is None:
                for k in threadcap.THREAD_VARS + (threadcap.JEMALLOC[0],):
                    os.environ.pop(k, None)
            else:
                threadcap.cap_threads(n)
            with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
                res_t[n] = ex.submit(sweep.thread_probe).result()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    check("thread caps: a spawned sweep worker capped at 1 has a polars pool of 1 and <= 5 OS threads (jemalloc off)",
          res_t[1][0] == 1 and res_t[1][1] <= 5 and (res_t[None][0] == 1 or res_t[1][1] < res_t[None][1]),
          f"capped (pool, threads) {res_t[1]}, uncapped {res_t[None]}")
    lg_path = os.path.join(tmp, "envprobe.log")
    sim.run_agent(f"{TS}/envprobe", os.path.join(m, "round1", "requests.jsonl"),
                  os.path.join(m, "public", "history.parquet"), os.path.join(m, "round1", "feedback_sl.parquet"),
                  os.path.join(tmp, "envprobe.csv"), 30, cores=1, log=lg_path)
    got_env = open(lg_path).read().split()
    check("run_round agents with --cores 1 get every thread cap (polars / rayon / BLAS / OMP / jemalloc)",
          all(f"{k}=1" in got_env for k in threadcap.THREAD_VARS)
          and "_RJEM_MALLOC_CONF=background_thread:false" in got_env, " ".join(got_env))

    # 9. clone rivals: an exact twin of lane A collides with our lane A agent on every offer
    m6 = os.path.join(tmp, "m6")
    sim.init_market(m6, seed=8, users=600, items=300, n_req=200, limit_s=120, rivals=("clone0", "clone1", "topscore"))
    res = rows(sim.run_round(m6, 1, {"la": f"{AG}/laneA"}, verbose=False))
    lg = pl.read_parquet(os.path.join(m6, ".hidden", "log_r1.parquet"))
    off = {a: lg.filter(pl.col("agent") == a)["item_id"].to_numpy() for a in ("la", "rival_A", "rival_B", "rival_C")}
    check("clone0 rival = exact twin of the laneA agent (100% collision)", res["la"]["status"] == "ok" and
          (off["la"] == off["rival_A"]).all(), f"clone1 overlap {np.mean(off['la'] == off['rival_B']):.2f}, "
                                               f"topscore overlap {np.mean(off['la'] == off['rival_C']):.2f}")


if __name__ == "__main__":
    main()
