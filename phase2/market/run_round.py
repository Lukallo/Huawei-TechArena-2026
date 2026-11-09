#!/usr/bin/env python3
"""Operator CLI for marketplace v2 (sim.py). One market folder = one world with 4 rounds.

  python phase2/market/run_round.py init   --market M [--seed 0] [--users 2000] [--items 1000] [--n-req 1000]
                                           [--rivals popular,recent,coclick] [--release own|all] [--limit 60]
                                           [--from-synth SYNTH_DIR]                                   # agent/box
  python phase2/market/run_round.py dry    --market M --sub DIR [--limit S]        # timed run on dev requests, no state
  python phase2/market/run_round.py round  --market M --round N --sub us=DIR [--sub other=DIR ...] [--retry] [--tag T]
  python phase2/market/run_round.py status --market M                                # results.tsv, our rows first

Submission contract: `cd DIR && python agent.py --requests REQ.jsonl --history HIST.parquet --feedback FB.parquet
--out OFFERS.csv`, one line `user_id,item_id[,propensity[,tag]]` per request (header optional). Hard limit (SIGKILL;
the limit includes imports and loading); what was written by then counts; missing or invalid lines = no offer.
`round --retry` re-runs the latest round with the same requests, rival offers and user noise (paired comparison);
the last run of a round is the one that counts and feeds the next round.
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("init")
    a.add_argument("--market", required=True)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--users", type=int, default=2000)
    a.add_argument("--items", type=int, default=1000)
    a.add_argument("--n-req", type=int, default=1000)
    a.add_argument("--rivals", default="popular,recent,coclick")
    a.add_argument("--release", choices=["own", "all"], default="own")
    a.add_argument("--limit", type=float, default=60.0)
    a.add_argument("--from-synth", default=None)
    d = sp.add_parser("dry")
    d.add_argument("--market", required=True)
    d.add_argument("--sub", required=True)
    d.add_argument("--limit", type=float, default=None)
    d.add_argument("--cores", type=int, default=0)
    r = sp.add_parser("round")
    r.add_argument("--market", required=True)
    r.add_argument("--round", type=int, required=True)
    r.add_argument("--sub", action="append", required=True, help="NAME=DIR (repeatable)")
    r.add_argument("--limit", type=float, default=None)
    r.add_argument("--cores", type=int, default=0)
    r.add_argument("--retry", action="store_true")
    r.add_argument("--tag", default="")
    s = sp.add_parser("status")
    s.add_argument("--market", required=True)
    x = ap.parse_args()

    if x.cmd == "init":
        rivals = [v for v in x.rivals.split(",") if v]
        bad = [v for v in rivals if v not in sim.RIVALS]
        if bad:
            raise SystemExit(f"unknown rivals {bad}; have {list(sim.RIVALS)}")
        cfg, hist = sim.init_market(x.market, x.seed, x.users, x.items, x.n_req, rivals, x.release, x.limit,
                                    x.from_synth)
        print(f"market {x.market}: {cfg['n_users']} users, {cfg['n_items']} items, history {hist.height:,} rows "
              f"({int(hist['clicked'].sum()):,} clicks), {len(rivals)} rivals, release={x.release}, "
              f"limit {x.limit:.0f}s, {x.n_req} requests/round")
    elif x.cmd == "dry":
        _check_sub(x.sub)
        sim.dry_run(x.market, x.sub, x.limit, x.cores)
    elif x.cmd == "round":
        subs = {}
        for v in x.sub:
            if "=" not in v:
                raise SystemExit(f"--sub wants NAME=DIR, got {v}")
            k, p = v.split("=", 1)
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", k):
                raise SystemExit(f"bad submission name {k!r}")
            _check_sub(p)
            subs[k] = os.path.abspath(p)
        sim.run_round(x.market, x.round, subs, x.limit, x.cores, x.retry, x.tag)
    else:
        with open(os.path.join(x.market, "results.tsv")) as f:
            lines = f.read().splitlines()
        print(lines[0])
        body = lines[1:]
        for ln in sorted(body, key=lambda s: (int(s.split("\t")[0]), "rival" in s.split("\t")[2])):
            print(ln)


def _check_sub(p):
    if not os.path.isfile(os.path.join(p, "agent.py")):
        raise SystemExit(f"{p}/agent.py not found")


if __name__ == "__main__":
    main()
