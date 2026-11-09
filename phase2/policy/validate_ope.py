#!/usr/bin/env python3
"""Validate the OPE estimators (ope.py) against exact counterfactuals in the practice market (red-team item 9).

    python phase2/policy/validate_ope.py --market-repo PATH [--worlds base,c0_hi,h2_clones,popbias]
                                         [--seeds 0,1,2,3] [--eps 0.1,0.3] [--users 2000 --items 1000 --n-req 1000]
                                         [--out DIR]

PATH = a checkout of `marsellus/market-v3` (sim.py v3, lanea_lib, the stateless learner). Nothing is imported from
it into ope.py; this script only drives the market.

Per (world, seed, logging eps), round 1:
  1. lane A is fitted on the world's history; the stateless learner's 5 arms (best, second, penalty, recent,
     mnlclone) give 5 candidate offers per request (slearn.arm_picks).
  2. LOGGING: the learner's own randomisation, arm ~ hash(salt, round, user) with probabilities (1-eps) on arm 0 and
     eps/5 on each arm, exactly as `agents/stateless` ships. The market responds; y = our released response.
  3. TRUTH: for each arm k, the same round is replayed with arm k's offers for every user (same world copy, rivals,
     users and seed). The market's noise is keyed by (seed, round, user, item), so this IS the counterfactual
     outcome for each user, not a fresh draw. truth_real = its mean response; truth_exp = its mean choice
     probability (p_item).
  4. ESTIMATES from the logged round only: IPS, SNIPS, DM, DR, SNDR with lane A's p(click) as the reward model, and
     DR/SNDR with a cross-fitted Platt-calibrated reward model (DRc, SNDRc). Item-level propensities.
Reported: per estimator, bias / RMSE / 95% CI coverage vs truth_real, and the decision check: does the arm with the
best estimate equal the truly best arm, and what does picking it cost (regret).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ope  # noqa: E402

WORLDS = {   # name -> (generator kwargs, v3 kwargs, rivals); a subset of market-v3 sweep.py WORLDS
    "base": ({}, {}, ["popular", "recent", "coclick"]),
    "c0_hi": (dict(c0=4.2), {}, ["popular", "recent", "coclick"]),
    "beta_lo": (dict(beta=2.35), {}, ["popular", "recent", "coclick"]),
    "popbias": (dict(pop_w=1.0), {}, ["popular", "recent", "coclick"]),
    "h2_clones": ({}, {}, ["clone1", "clone2"]),
    "h2_twin": ({}, {}, ["clone0", "clone1"]),
    "v3_typed": ({}, dict(typed=True), ["popular", "recent", "coclick"]),
}
EST = ["IPS", "SNIPS", "DM", "DR", "SNDR", "DRc", "SNDRc"]


def setup_paths(repo):
    mk = os.path.join(repo, "phase2", "market")
    for p in (repo, os.path.join(repo, "phase2", "offer"), mk, os.path.join(mk, "agents"),
              os.path.join(mk, "agents", "stateless")):
        if p not in sys.path:
            sys.path.insert(0, p)


def run_case(world, seed, eps_list, a):
    import polars as pl
    import sim
    import lanea_lib as la
    import slearn
    from rivals import Stats
    gen, v3, rivals = WORLDS[world]
    t0 = time.time()
    w0, hist = sim.World.generate(a.users, a.items, seed, **gen, v3=dict(v3))
    m = la.fit(hist, w0.n_items)
    stats = Stats(hist, w0.n_items)
    w = copy.deepcopy(w0)
    r = 1
    if not w.is_v2:
        w.advance(r, seed)
    req = sim.make_requests(w, r, a.n_req, seed, sim.T0 + 7 * sim.DAY)
    n = len(req)
    users = np.array([q["user_id"] for q in req], np.int64)
    empty = sim.empty_feedback(bool(w.opt("typed")), w.opt("session_len") > 1)
    picks = slearn.arm_picks(m, req, empty)                          # (K, n)
    K = picks.shape[0]
    riv = sim.rival_offers(rivals, stats, req, lambda rn: empty, seed, r)
    hs = la.interface_hists(req)
    q_arm = m.score(hs, picks.T.copy())                              # (n, K) lane A p(click) of each arm's item
    q_arm = np.where(np.isfinite(q_arm), q_arm, 0.0)

    def play(items):
        ww = copy.deepcopy(w)
        offers = {"us": np.asarray(items, np.int64), **riv}
        meta = {k: [(None, None, None)] * n for k in offers}
        rows, log, released = sim.market_step(ww, req, offers, meta, seed, r, "own")
        fb = released["us"]
        y = dict(zip(fb["request_id"].to_list(), fb["response"].to_list()))
        lg = log.filter(pl.col("agent") == "us")
        if "step" in lg.columns:
            lg = lg.filter(pl.col("step") == 0)
        pexp = dict(zip(lg["request_id"].to_list(), lg["p_item"].to_list()))
        ids = [q["request_id"] for q in req]
        return (np.array([float(y.get(i, 0)) for i in ids]), np.array([float(pexp.get(i, 0.0)) for i in ids]),
                rows["us"])

    truth_real, truth_exp = np.zeros(K), np.zeros(K)
    for k in range(K):
        yk, pk, _ = play(picks[k])
        truth_real[k], truth_exp[k] = yk.mean(), pk.mean()
    out = []
    for eps in eps_list:
        probs = slearn.arm_probs(0, eps)
        arm, _ = slearn.assign(r, users, probs, slearn.CFG["salt"])
        items = picks[arm, np.arange(n)]
        y, _, row = play(items)
        mu = ope.item_propensity(probs, picks, items)
        q_log = q_arm[np.arange(n), arm]
        q_cal_log, ab = ope.calibrate_reward(q_log, y, folds=2, seed=seed)
        for k in range(K):
            pi = ope.item_propensity(np.eye(K)[k], picks, items)
            est = ope.estimate_all(y, mu, pi, q_log, q_arm[:, k])
            qc_pi = ope.apply_platt(q_arm[:, k], ab)
            w_ = ope.weights(pi, mu)
            est["DRc"] = ope.dr(y, w_, q_cal_log, qc_pi)
            est["SNDRc"] = ope.sndr(y, w_, q_cal_log, qc_pi)
            for name, e in est.items():
                out.append(dict(world=world, seed=seed, eps=eps, arm=slearn.ARMS[k], estimator=name, value=e.value,
                                se=e.se, lo=e.lo, hi=e.hi, ess=e.ess, truth_real=float(truth_real[k]),
                                truth_exp=float(truth_exp[k]), logged_value=float(y.mean()),
                                n_logged_arm=int((arm == k).sum()), n_item_match=int((pi > 0).sum()), n=n))
    print(f"[ope] {world} seed {seed}: truth {np.round(truth_real, 3).tolist()} in {time.time() - t0:.0f}s",
          file=sys.stderr, flush=True)
    return out


def report(rows):
    import polars as pl
    df = pl.DataFrame(rows).with_columns(err=pl.col("value") - pl.col("truth_real"),
                                         cover=(pl.col("lo") <= pl.col("truth_real")) & (pl.col("truth_real") <= pl.col("hi")))
    L = []
    L.append("## Estimator accuracy vs the exact counterfactual (truth_real), all worlds x seeds x arms\n")
    L.append("| eps | estimator | bias | RMSE | mean SE | 95% CI coverage | median ESS |")
    L.append("|---|---|---|---|---|---|---|")
    for (eps, name), g in sorted(df.group_by(["eps", "estimator"]), key=lambda t: (t[0][0], EST.index(t[0][1]))):
        L.append(f"| {eps} | {name} | {g['err'].mean():+.4f} | {np.sqrt((g['err'] ** 2).mean()):.4f} | "
                 f"{g['se'].mean():.4f} | {g['cover'].mean():.2f} | {g['ess'].median():.0f} |")
    L.append("\n## By arm (eps pooled): RMSE of DR / SNIPS, and how many logged rows hit the arm's item\n")
    L.append("| arm | truth (mean) | rows matching arm item (mean) | RMSE SNIPS | RMSE DR | RMSE SNDRc | DM bias |")
    L.append("|---|---|---|---|---|---|---|")
    for arm in ["best", "second", "penalty", "recent", "mnlclone"]:
        g = df.filter(pl.col("arm") == arm)
        if not g.height:
            continue
        f = lambda e: float(np.sqrt((g.filter(pl.col('estimator') == e)['err'] ** 2).mean()))  # noqa: E731
        L.append(f"| {arm} | {g['truth_real'].mean():.3f} | {g['n_item_match'].mean():.0f} | {f('SNIPS'):.4f} | "
                 f"{f('DR'):.4f} | {f('SNDRc'):.4f} | {g.filter(pl.col('estimator') == 'DM')['err'].mean():+.4f} |")
    L.append("\n## Decision check: pick the arm with the best estimate (per world, seed, eps)\n")
    L.append("| eps | estimator | picks the truly best arm | mean regret (share points) | worst regret |")
    L.append("|---|---|---|---|---|")
    for eps in sorted(df["eps"].unique().to_list()):
        for name in EST:
            hits, regs = [], []
            for _, g in df.filter((pl.col("eps") == eps) & (pl.col("estimator") == name)).group_by(["world", "seed"]):
                tr = g["truth_real"].to_numpy()
                pick = int(np.argmax(g["value"].to_numpy()))
                hits.append(pick == int(np.argmax(tr)))
                regs.append(tr.max() - tr[pick])
            if hits:
                L.append(f"| {eps} | {name} | {np.mean(hits):.0%} ({sum(hits)}/{len(hits)}) | {np.mean(regs):.4f} | "
                         f"{max(regs):.4f} |")
    L.append("\n## Per world (eps pooled): DR vs SNIPS RMSE\n")
    L.append("| world | RMSE SNIPS | RMSE DR | RMSE SNDRc | DM bias | truth spread (best - worst arm) |")
    L.append("|---|---|---|---|---|---|")
    for wd in [w for w in WORLDS if w in set(df["world"].to_list())]:
        g = df.filter(pl.col("world") == wd)
        f = lambda e: float(np.sqrt((g.filter(pl.col('estimator') == e)['err'] ** 2).mean()))  # noqa: E731
        t = g.filter(pl.col("estimator") == "DM").group_by(["seed", "eps"]).agg(
            (pl.col("truth_real").max() - pl.col("truth_real").min()).alias("s"))["s"].mean()
        L.append(f"| {wd} | {f('SNIPS'):.4f} | {f('DR'):.4f} | {f('SNDRc'):.4f} | "
                 f"{g.filter(pl.col('estimator') == 'DM')['err'].mean():+.4f} | {t:.4f} |")
    return "\n".join(L), df


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--market-repo", required=True)
    ap.add_argument("--worlds", default="base,c0_hi,popbias,h2_clones")
    ap.add_argument("--seeds", default="0,1,2,3")
    ap.add_argument("--eps", default="0.1,0.3")
    ap.add_argument("--users", type=int, default=2000)
    ap.add_argument("--items", type=int, default=1000)
    ap.add_argument("--n-req", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    setup_paths(os.path.abspath(a.market_repo))
    eps_list = [float(x) for x in a.eps.split(",")]
    rows = []
    t0 = time.time()
    for world in a.worlds.split(","):
        for seed in [int(s) for s in a.seeds.split(",")]:
            rows += run_case(world, seed, eps_list, a)
    md, df = report(rows)
    head = (f"# OPE validation (phase2/policy/validate_ope.py)\n\nmarket repo {a.market_repo}; worlds {a.worlds}; "
            f"seeds {a.seeds}; logging eps {a.eps}; {a.users} users, {a.items} items, {a.n_req} requests (round 1); "
            f"{time.time() - t0:.0f}s.\n")
    print(head + "\n" + md)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        df.write_parquet(os.path.join(a.out, "ope_rows.parquet"))
        with open(os.path.join(a.out, "OPE.md"), "w") as f:
            f.write(head + "\n" + md + "\n")
        with open(os.path.join(a.out, "args.json"), "w") as f:
            json.dump(vars(a), f)


if __name__ == "__main__":
    main()
