#!/usr/bin/env python3
"""Test harness for venue/diagnose.py: simulate released round-1 responses in known worlds, check the diagnostic
names the right world, and time it.

  python venue/test_diagnose.py [--out DIR] [--seeds 0,1,2] [--n-req 3000] [--predictor laneA,oracle]
                                [--timing 100000] [--quick]

Worlds (same users, items, utilities and rivals as phase2/market/sim.py: u = beta*u.v + gamma*1[in last 20 clicks],
no-choice c_u ~ N(2.8, 0.6^2); rivals popular / recent / coclick from rivals.py; our offer = lane A argmax):
  U1  soft MNL (Gumbel noise; the market sim)          U2  threshold + argmax: best offer if its u > c_u
  U3  threshold + uniform among offers with u > c_u     U4  MNL with a position effect: u -= 1.0 * position
Collision rules (release=all worlds; who is credited when the chosen item was offered by k >= 2 agents):
  split (all credited, reward 1/k), first (lowest position), faster (lowest latency), nobody.
Release: 'own' (our rows only, chosen_item null, as phase2/market release=own) or 'all' (every agent's rows,
chosen_item, reward, a random display position per agent; latency only in the faster world).
Predictor for our p: laneA (the GBDT score of our offer: what we will really have) or oracle (true utility of our
offer + N(0, 0.3) noise: the best case). market-v3 has no U2/U3/U4 worlds yet, so they are simulated here.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [HERE, REPO, os.path.join(REPO, "phase2", "offer"), os.path.join(REPO, "phase2", "market"),
                os.path.join(HERE, "agents")]
import sim  # noqa: E402
from rivals import RIVALS, Stats  # noqa: E402
import diagnose  # noqa: E402

RIV = ["popular", "recent", "coclick"]


def setup(out, seed, n_users, n_items, n_req):
    """World, history, round-1 requests, lane A model and every agent's offer. Cached per seed."""
    import venue_offer as vo
    import offer
    d = os.path.join(out, f"seed{seed}")
    os.makedirs(os.path.join(d, "data"), exist_ok=True)
    w, hist = sim.World.generate(n_users, n_items, seed)
    hist.write_parquet(os.path.join(d, "data", "history.parquet"))
    req = sim.make_requests(w, 1, n_req, seed, sim.T0 + 7 * sim.DAY)
    sim.write_requests(os.path.join(d, "requests.jsonl"), req)
    mp = os.path.join(d, "model", "model.pkl")
    if os.path.exists(mp):
        m = offer.OfferModel.load(mp)
    else:
        t = time.time()
        m = vo.fit_model(hist, req, n_items)
        os.makedirs(os.path.dirname(mp), exist_ok=True)
        m.save(mp)
        print(f"  seed {seed}: lane A fitted in {time.time() - t:.1f}s", flush=True)
    bundle = os.path.join(d, "bundle")              # native model files only, as in a venue bundle (no pickle)
    if not os.path.exists(os.path.join(bundle, "model_meta.json")):
        os.makedirs(bundle, exist_ok=True)
        vo.export_native(m, bundle)
    offer.set_model(m)
    hs = vo.histories(req)
    cand = m.candidates(hs, 50)
    p = m.score(hs, cand)
    j = np.argmax(p, 1)
    ours = cand[np.arange(len(req)), j]
    p_ours = p[np.arange(len(req)), j]
    stats = Stats(hist, w.n_items)
    O = [ours]
    for k, r in enumerate(RIV):
        rng = np.random.default_rng([seed, 1, 1000 + k])
        O.append(np.array(RIVALS[r](stats, req, None, rng), np.int64))
    O = np.stack(O, 1)
    users = np.array([q["user_id"] for q in req], np.int64)
    util = w.beta * np.einsum("nd,nad->na", w.U[users], w.V[O])
    for r, q in enumerate(req):
        last = set(q["history_item_ids"])
        util[r] += w.gamma * np.isin(O[r], list(last))
    return dict(dir=d, w=w, req=req, users=users, O=O, util=util, c=w.cu[users], p_laneA=p_ours, model_dir=bundle)


def simulate(S, world, rule, release, predictor, seed, delta=1.0):
    """Released responses of one world. Returns (feedback DataFrame, our p per request)."""
    rng = np.random.default_rng([seed, zlib.crc32(f'{world}|{rule}|{release}|{predictor}'.encode())])
    O, util, c = S["O"].copy(), S["util"].copy(), S["c"]
    n, A = O.shape
    if rule == "twin":             # rival A copies our offer for 95% of users (an exact lane A twin), split credit
        m = rng.random(n) < 0.95
        O[m, 1], util[m, 1] = O[m, 0], util[m, 0]
    util0 = util.copy()            # before the position term: what a predictor of item appeal can know
    first = np.ones((n, A), bool)
    for a in range(1, A):
        first[:, a] = ~(O[:, :a] == O[:, [a]]).any(1)
    pos = np.argsort(rng.random((n, A)), 1)            # display position of each agent's offer (0 = first)
    if world == "U4":
        util = util - delta * pos
    zu = np.where(first, util, -np.inf)
    if world in ("U1", "U4"):
        g = rng.gumbel(size=(n, A))
        tot = zu + g
        b = np.argmax(tot, 1)
        pick = tot[np.arange(n), b] > c + rng.gumbel(size=n)
    elif world == "U2":
        b = np.argmax(zu, 1)
        pick = zu[np.arange(n), b] > c
    elif world == "U3":
        acc = zu > c[:, None]
        r = rng.random((n, A)) * acc
        b = np.argmax(r, 1)
        pick = acc.any(1)
    chosen = np.where(pick, O[np.arange(n), b], -1)
    offered = O == chosen[:, None]
    k = offered.sum(1)
    # per-agent mean latency + per-request jitter wide enough that the speed order inside a pair flips (what the
    # faster-wins rule must see before it may switch; a fixed order is tested in venue/test_adversarial.py)
    lat = np.array([0.8, 0.5, 1.2, 1.0])[None, :] + 1.5 * rng.random((n, A))
    resp = offered.copy()
    reward = offered / np.maximum(k, 1)[:, None]
    coll = k >= 2
    if rule == "first":
        win = np.argmin(np.where(offered, pos, 99), 1)
        resp = np.where(coll[:, None], np.arange(A)[None, :] == win[:, None], offered) & offered
        reward = resp.astype(float)
    elif rule == "faster":
        win = np.argmin(np.where(offered, lat, 99), 1)
        resp = np.where(coll[:, None], np.arange(A)[None, :] == win[:, None], offered) & offered
        reward = resp.astype(float)
    elif rule == "nobody":
        resp = offered & ~coll[:, None]
        reward = resp.astype(float)
    names = ["self"] + [f"rival_{chr(65 + i)}" for i in range(A - 1)]
    rid = [q["request_id"] for q in S["req"]]
    cols = {"round": np.ones(n * A, np.int32), "request_id": rid * A, "user_id": np.tile(S["users"], A),
            "agent": np.repeat(names, n), "item_id": O.T.ravel(), "response": resp.T.ravel().astype(np.int8),
            "chosen_item": np.tile(chosen, A), "reward": reward.T.ravel(), "position": pos.T.ravel()}
    if rule == "faster":
        cols["latency"] = lat.T.ravel()
    if rule == "value":            # items carry values (constant per item)
        cols["value"] = 1.0 + (O.T.ravel() * 2654435761 % 1000) / 100.0
    if predictor.startswith("oracle"):   # true utility (no position term) + N(0, 0.3): for every offered item;
        z = util0 - 2.8 + 0.3 * rng.standard_normal((n, A))    # oracle/3, oracle*3: mis-scaled (review item 1)
        z = z / 3 if predictor == "oracle/3" else (z * 3 if predictor == "oracle*3" else z)
        P = 1 / (1 + np.exp(-z))
    else:                          # lane A: our own offer only (rival items are scored by diagnose --model)
        P = np.full((n, A), np.nan)
        P[:, 0] = S["p_laneA"]
    cols["p"] = P.T.ravel()
    fb = pl.DataFrame(cols)
    if release == "own":
        fb = fb.filter(pl.col("agent") == "self").drop(["reward", "position"]).with_columns(
            chosen_item=pl.lit(None, pl.Int64))
    return fb, P[:, 0]


def run_case(S, world, rule, release, predictor, seed, boot, use_model=False, extra=None):
    d = os.path.join(S["dir"], f"{world}_{rule}_{release}_{predictor}")
    os.makedirs(d, exist_ok=True)
    fb, p = simulate(S, world, rule, release, predictor, seed)
    fb.write_parquet(os.path.join(d, "r1.parquet"))
    with open(os.path.join(d, "offers.csv"), "w") as f:
        f.write("user_id,item_id,propensity,tag,p\n")
        for u, i, pp in zip(S["users"], S["O"][:, 0], p):
            f.write(f"{u},{i},1.0,argmax,{pp:.6f}\n")
    argv = [os.path.join(d, "r1.parquet"), "--offers", os.path.join(d, "offers.csv"), "--requests",
            os.path.join(S["dir"], "requests.jsonl"), "--data", os.path.join(S["dir"], "data"),
            "--json", os.path.join(d, "diagnose.json"), "--boot", str(boot), "--quiet"]
    if use_model or (predictor == "laneA" and release == "all"):
        argv += ["--model", S["model_dir"]]
    argv += extra or []
    t = time.time()
    rep = diagnose.main(argv)
    return rep, time.time() - t


def judge(rep, world, rule, release):
    """Did the diagnostic name the world? Returns dict of checks (True / False / None = not applicable)."""
    um = rep["2_user_model"].get("user_model")
    want = {"U1": "U1", "U4": "U1", "U2": "U2", "U3": "U3"}[world]
    # exact = names the world; compatible = an honest set that contains it (U1|U2, U2/U3?, X?); wrong otherwise
    cands = set(um.replace("?", "").replace("|", "/").split("/")) if um else set()
    firm = bool(um) and "?" not in um and "|" not in um and "/" not in um
    grade = "exact" if um == want else ("compatible" if want in cands else
                                        ("confidently wrong" if firm else "uncertain, misses"))
    out = {"user_model": grade, "user_model_said": um}
    pos = rep["3_position"]
    if pos.get("available"):
        out["position"] = bool(pos["effect"]) == (world == "U4")
    col = rep["4_collisions"]
    if release == "all" and col.get("available"):
        r = col["rule"]
        exp = {"split": "split", "twin": "split", "value": "split", "first": "first position", "faster": "faster",
               "nobody": "nobody"}[rule]
        out["collision"] = r.startswith(exp) or (rule == "faster" and "faster" in r)
        out["collision_said"] = r
    # policy (decision #46): ALWAYS mask; possible switches are CANDIDATE lines, each with >= 3 CHECK lines
    s = rep["7_policy"]["policy"]
    want = {"nobody": ["mnlclone"], "twin": ["mnlclone"], "value": ["value"]}.get(rule, [])
    # 'faster' here: bot rivals (popular / recent / coclick), our offer shared on far fewer than 50% of requests:
    # no r1 --fast candidate (winston's review 5: with bots mask beats re-offer)
    if release == "own":
        want = [x for x in want if x == "value"]          # collisions are invisible with own-only feedback
    cands = sorted(c["label"] for c in s.get("candidates") or [])
    out["policy"] = (s["rung"] == "mask" and s["default"] and not s["switch_rules"] and s["explore_pct"] == 0
                     and cands == sorted(want) and all(len(c.get("checklist") or []) >= 3
                                                       for c in s.get("candidates") or []))
    out["policy_said"] = s["rung"] + "".join("+" + c for c in cands)
    return out


def adapter_tests(out):
    """Review items 4, 5, 6, 7, 11 on tiny hand-made files (in-process)."""
    d = os.path.join(out, "adapter")
    os.makedirs(d, exist_ok=True)

    def write(name, text):
        p = os.path.join(d, name)
        with open(p, "w", encoding="utf-8") as f:
            f.write(text)
        return p

    def run(path, *extra):
        try:
            rep = diagnose.main([path, "--quiet", "--boot", "20", "--json", os.path.join(d, "out.json"), *extra])
            return rep, None
        except SystemExit as e:
            return None, str(e)

    rng = np.random.default_rng(0)
    res = {}
    # 4: score / rank / chosen are NOT used as p / position / response
    lines = ["user_id,item_id,response,score,rank,chosen"] + [
        f"{u},{rng.integers(50)},{int(rng.random() < .3)},{rng.random():.3f},{rng.integers(4)},{rng.integers(2)}"
        for u in range(300)]
    rep, err = run(write("ambiguous.csv", "\n".join(lines) + "\n"))
    res["score_rank_chosen_not_guessed"] = (err is None and not rep["input"]["positions"] and
                                            "our_p" not in rep["5_families"]["families"] and
                                            rep["input"]["column_map"].get("score") == "(ignored)")
    lines = ["user_id,item_id,chosen"] + [f"{u},{u % 7},{u % 2}" for u in range(50)]
    rep, err = run(write("chosen_only.csv", "\n".join(lines) + "\n"))
    res["chosen_needs_explicit_map"] = err is not None and "--map" in err
    rep, err = run(os.path.join(d, "chosen_only.csv"), "--map", "chosen=response")
    res["explicit_map_works"] = err is None and rep["input"]["column_map"].get("chosen") == "response"
    # 5: string ids, chosen 'none' / '' = no pick, one map for item_id and chosen_item; 6: duplicates dropped
    lines = ["request_id,user_id,agent,item_id,response,chosen_item"]
    n_nopick = 0
    for q in range(200):
        items = [f"song_{(q + k) % 37}" for k in range(3)]
        ch = items[q % 3] if q % 4 else ("none" if q % 8 else "")
        n_nopick += ch in ("none", "")
        for k, ag in enumerate(["self", "rival_A", "rival_B"]):
            lines.append(f"q{q},user_{q},{ag},{items[k]},{int(items[k] == ch)},{ch}")
    lines.append(lines[1])                            # an exact duplicate row
    rep, err = run(write("strings.csv", "\n".join(lines) + "\n"))
    res["string_ids_and_nopick"] = err is None and abs(rep["1_no_pick"]["no_pick_rate"] - n_nopick / 200) < 1e-9
    res["duplicates_dropped"] = err is None and rep["input"]["duplicates_dropped"] == 1
    # 7: several rows per request without an agent column -> clear exit
    lines = ["request_id,user_id,item_id,response"] + [f"q{q},{q},{q % 5 + k},0" for q in range(30) for k in range(2)]
    rep, err = run(write("no_agent.csv", "\n".join(lines) + "\n"))
    res["release_all_without_agent_refused"] = err is not None and "agent" in err
    # 11: missing user id -> error; a BOM in the header is fine
    rep, err = run(write("missing_user.csv", "user_id,item_id,response\n1,2,1\n,3,0\n"))
    res["missing_user_refused"] = err is not None and "user_id" in err
    p = os.path.join(d, "bom.csv")
    with open(p, "w", encoding="utf-8-sig") as f:
        f.write("user_id,item_id,response\n" + "".join(f"{u},{u % 9},{u % 3 == 0:d}\n" for u in range(120)))
    rep, err = run(p)
    res["bom_header_ok"] = err is None and rep["input"]["rows"] == 120
    # runbook (c): a parent folder holding the same released file twice (e.g. released/us and released/copy)
    par = os.path.join(d, "released")
    for sub in ("us", "copy"):
        os.makedirs(os.path.join(par, sub), exist_ok=True)
        with open(os.path.join(par, sub, "r1.csv"), "w") as f:
            f.write("user_id,item_id,response\n" + "".join(f"{u},{u % 9},{u % 3 == 0:d}\n" for u in range(120)))
    rep, err = run(par)
    res["duplicate_file_read_once"] = err is None and rep["input"]["rows"] == 120
    print(f"  adapter tests: {res}", flush=True)
    return res


def guard_tests(S, out):
    """--guard (what run.sh passes), in fresh processes: a normal run passes with the native bundle; a symlink in the
    responses folder that points outside the given paths is refused; a hidden folder is never read."""
    import shutil
    import subprocess
    d = os.path.join(out, "guard")
    shutil.rmtree(d, ignore_errors=True)
    fb_dir = os.path.join(d, "fb")
    os.makedirs(os.path.join(fb_dir, ".hidden"))
    src = os.path.join(S["dir"], "U1_split_own_laneA", "r1.parquet")
    if not os.path.exists(src):
        fb, _ = simulate(S, "U1", "split", "own", "laneA", 0)
        os.makedirs(os.path.dirname(src), exist_ok=True)
        fb.write_parquet(src)
    shutil.copy(src, os.path.join(fb_dir, "r1.parquet"))
    with open(os.path.join(fb_dir, ".hidden", "secret.csv"), "w") as f:
        f.write("user_id,item_id,response\nnot,a,number\n")      # would crash the adapter if it were read
    base = [sys.executable, os.path.join(HERE, "diagnose.py"), "--guard", "--model", S["model_dir"], "--requests",
            os.path.join(S["dir"], "requests.jsonl"), "--data", os.path.join(S["dir"], "data"), "--boot", "20",
            "--quiet", "--json", os.path.join(d, "out", "diagnose.json")]
    r1 = subprocess.run(base[:2] + [fb_dir] + base[2:], capture_output=True, text=True)
    try:
        rows_read = json.load(open(os.path.join(d, "out", "diagnose.json")))["input"]["rows"]
    except Exception:
        rows_read = -1
    hidden_skipped = rows_read == pl.read_parquet(src).height
    outside = os.path.join(out, "outside.parquet")
    shutil.copy(src, outside)
    os.symlink(outside, os.path.join(fb_dir, "r2.parquet"))
    r2 = subprocess.run(base[:2] + [fb_dir] + base[2:], capture_output=True, text=True)
    os.remove(os.path.join(fb_dir, "r2.parquet"))
    # review 7: the --json output folder is write-only: a symlink into it from the responses folder is refused
    jdir = os.path.join(d, "jsonout")
    os.makedirs(jdir, exist_ok=True)
    shutil.copy(src, os.path.join(jdir, "planted.parquet"))
    os.symlink(os.path.join(jdir, "planted.parquet"), os.path.join(fb_dir, "r3.parquet"))
    argv3 = [a_ if a_ != os.path.join(d, "out", "diagnose.json") else os.path.join(jdir, "d.json") for a_ in base]
    r3 = subprocess.run(argv3[:2] + [fb_dir] + argv3[2:], capture_output=True, text=True)
    os.remove(os.path.join(fb_dir, "r3.parquet"))
    # globs are expanded before guarding: a glob argument works under the guard
    r4 = subprocess.run(base[:2] + [os.path.join(fb_dir, "r*.parquet")] + base[2:], capture_output=True, text=True)
    res = {"guarded_run_ok": r1.returncode == 0 and "json:" in r1.stdout, "hidden_folder_skipped": hidden_skipped,
           "symlink_outside_refused": r2.returncode != 0 and "guard" in (r2.stderr + r2.stdout),
           "json_folder_not_readable": r3.returncode != 0 and "guard" in (r3.stderr + r3.stdout),
           "glob_under_guard_ok": r4.returncode == 0 and "json:" in r4.stdout,
           "failure_says_keep_mask": "KEEP the current policy" in (r2.stderr + r2.stdout)}
    print(f"  guard tests: {res}" + ("" if all(res.values()) else f"\n{r1.stderr[-800:]}\n{r2.stderr[-800:]}\n{r3.stderr[-400:]}\n{r4.stderr[-400:]}"),
          flush=True)
    return res


def timing(S, n_target, boot, out):
    """100k-scale timing: tile the round (fresh request / user ids) and run own + all releases, with lane A."""
    fb, p = simulate(S, "U1", "split", "all", "laneA", 0)
    reps = int(np.ceil(n_target / len(S["req"])))
    d = os.path.join(out, "timing")
    os.makedirs(d, exist_ok=True)
    nu = int(S["users"].max()) + 1
    parts = []
    with open(os.path.join(d, "requests.jsonl"), "w") as f:
        for k in range(reps):
            for q in S["req"]:
                q2 = dict(q, request_id=f"{q['request_id']}_{k}", user_id=q["user_id"] + k * nu)
                f.write(json.dumps(q2) + "\n")
            parts.append(fb.with_columns(request_id=pl.col("request_id") + f"_{k}", user_id=pl.col("user_id") + k * nu))
    big = pl.concat(parts)
    own_req = big.filter(pl.col("agent") == "self").height
    res = {}
    for rel in ("own", "all"):
        x = big if rel == "all" else big.filter(pl.col("agent") == "self").drop(["reward", "position"]).with_columns(
            chosen_item=pl.lit(None, pl.Int64))
        x.write_parquet(os.path.join(d, f"r1_{rel}.parquet"))
        with open(os.path.join(d, "offers.csv"), "w") as f:
            f.write("user_id,item_id,p\n")
            for k in range(reps):
                for u, i, pp in zip(S["users"] + k * nu, S["O"][:, 0], p):
                    f.write(f"{u},{i},{pp:.6f}\n")
        argv = [os.path.join(d, f"r1_{rel}.parquet"), "--offers", os.path.join(d, "offers.csv"), "--requests",
                os.path.join(d, "requests.jsonl"), "--data", os.path.join(S["dir"], "data"), "--model", S["model_dir"],
                "--json", os.path.join(d, f"diagnose_{rel}.json"), "--boot", str(boot), "--quiet",
                "--refit-out", os.path.join(d, "refit")]
        t = time.time()
        diagnose.main(argv)
        res[rel] = {"rows": x.height, "requests": own_req, "seconds": round(time.time() - t, 1)}
        print(f"  timing release={rel}: {x.height:,} rows / {own_req:,} requests: {res[rel]['seconds']}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(os.environ.get("VENUE_WORK", os.path.expanduser("~/venue_work")),
                                                  "diag_test"))
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--n-req", type=int, default=3000)
    ap.add_argument("--users", type=int, default=4000)
    ap.add_argument("--items", type=int, default=1000)
    ap.add_argument("--predictor", default="oracle,oracle/3,oracle*3,laneA")
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--timing", type=int, default=100000, help="responses for the timing run (0 = skip)")
    ap.add_argument("--quick", action="store_true", help="one seed, no timing (smoke test)")
    ap.add_argument("--max-seconds", type=float, default=60.0, help="timing gate per diagnose run")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.predictor, a.timing, a.n_req, a.users, a.boot = "0", "oracle,oracle/3", 0, 2000, 3000, 100
    os.makedirs(a.out, exist_ok=True)
    cases = [("U1", "split", "own"), ("U2", "split", "own"), ("U3", "split", "own"), ("U4", "split", "all"),
             ("U1", "split", "all"), ("U1", "first", "all"), ("U1", "faster", "all"), ("U1", "nobody", "all"),
             ("U2", "split", "all"), ("U3", "split", "all"), ("U1", "twin", "all"), ("U1", "twin", "own"),
             ("U1", "value", "own")]
    rows, fails = [], 0
    S0 = None
    for seed in [int(s) for s in a.seeds.split(",")]:
        S = setup(a.out, seed, a.users, a.items, a.n_req)
        S0 = S0 or S
        for pred in a.predictor.split(","):
            for (world, rule, rel) in cases:
                use_model = (pred == "laneA" and world == "U1" and rule == "split" and rel == "own")
                rep, el = run_case(S, world, rule, rel, pred, seed, a.boot, use_model)
                j = judge(rep, world, rule, rel)
                rows.append(dict(seed=seed, pred=pred, world=world, rule=rule, release=rel, s=round(el, 1), **j,
                                 best=rep["5_families"]["best"]))
                r = rows[-1]
                print(f"seed {seed} {pred:8s} {world} {rule:6s} {rel:3s}  user_model {r['user_model_said']:8s} "
                      f"{r['user_model']:14s} pos {r.get('position', '-')!s:5s} "
                      f"coll {r.get('collision_said', '-')!s:38s} {r.get('collision', '-')!s:5s} "
                      f"policy {r['policy_said']:12s} {'ok' if r['policy'] else 'WRONG'}  ({r['s']}s)", flush=True)
    print("\n== identification (share of seeds): exact / confidently wrong user model; position, collision, policy")
    acc = {}
    for r in rows:
        acc.setdefault((r["pred"], r["world"], r["rule"], r["release"]), []).append(r)
    for key, rs in acc.items():
        ex = np.mean([x["user_model"] == "exact" for x in rs])
        cw = np.mean([x["user_model"] == "confidently wrong" for x in rs])
        pos = [x["position"] for x in rs if "position" in x]
        col = [x["collision"] for x in rs if "collision" in x]
        said = sorted({x["user_model_said"] for x in rs})
        print(f"  {key[0]:8s} {key[1]} {key[2]:6s} {key[3]:3s}  user model exact {ex:.2f} conf-wrong {cw:.2f} {said}"
              f"{'  position %.2f' % np.mean(pos) if pos else ''}{'  collision %.2f' % np.mean(col) if col else ''}"
              f"  policy {np.mean([x['policy'] for x in rs]):.2f} {sorted({x['policy_said'] for x in rs})}")
    summary = {"rows": rows}
    # gates (review): never a confidently wrong user model, for ANY predictor; the policy line right everywhere;
    # position and collision rules right everywhere
    for r in rows:
        if r["user_model"] == "confidently wrong" or not r["policy"]:
            fails += 1
        if r.get("position") is False or r.get("collision") is False:
            fails += 1
    at = adapter_tests(a.out)
    summary["adapter"] = at
    fails += sum(not v for v in at.values())
    if S0 is not None:
        g = guard_tests(S0, a.out)
        summary["guard"] = g
        fails += sum(not v for v in g.values())
    if a.timing and S0 is not None:
        summary["timing"] = timing(S0, a.timing, a.boot, a.out)
        for rel, t in summary["timing"].items():
            if t["seconds"] > a.max_seconds:
                print(f"TIMING FAIL release={rel}: {t['seconds']}s > {a.max_seconds}s")
                fails += 1
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    n_checks = len(rows) * 2 + len(summary.get("adapter", {})) + len(summary.get("guard", {})) + \
        len(summary.get("timing", {}))
    print(f"\nDIAGNOSE TEST {'PASS' if fails == 0 else 'FAIL'} ({fails} failed of ~{n_checks} gated checks)  "
          f"summary {os.path.join(a.out, 'summary.json')}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
