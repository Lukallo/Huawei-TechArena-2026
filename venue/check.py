#!/usr/bin/env python3
"""Check a submission folder: format, self-containment, and a timed dry run in a FRESH process under the limit.

  python venue/check.py SUB [--limit S] [--data DIR] [--feedback FB.parquet] [--n-req N] [--cores N] [--no-importtime]

1. Format: agent.py present, every .py compiles, no symlinks, size; BUILD.json read if present (stub rungs flagged).
2. The folder is COPIED to $VENUE_WORK/check/<name>/ and run from there with PYTHONPATH unset, so anything that
   still imports from the repo fails here and not at the venue.
3. Timed dry run through phase2/market/sim.run_agent (fresh process group, SIGKILL at the limit, the limit includes
   imports): requests = DATA/dev_requests.jsonl, or N requests built from the history (--n-req).
   Offers parsed with sim.parse_offers (the market's own rules).
4. Gate (red-team item 4): PASS iff status ok, every request has a valid offer and wall time <= 0.5 x limit.
   WARN if it finishes but above 0.5 x limit or with missing offers. FAIL if killed, crashed or no valid offer.
5. Import costs: a second run with PYTHONPROFILEIMPORTTIME=1 (same as python -X importtime), top modules reported.
Exit 0 = PASS or WARN, 1 = FAIL.
"""
from __future__ import annotations

import argparse
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path[:0] = [REPO, os.path.join(REPO, "phase2", "market")]
WORK = os.environ.get("VENUE_WORK", os.path.expanduser("~/venue_work"))


def synth_requests(hist_path, n, path):
    """Exactly n requests, 1 h after the history ends, each with a user's last 20 clicks. Up to the number of users
    in the history they are distinct real users; beyond that, users are sampled WITH replacement and their histories
    reused under new user ids (one request per user id, as the market requires). Returns (n, n_cloned)."""
    import numpy as np
    import polars as pl
    h = pl.read_parquet(hist_path, columns=["user_id", "item_id", "timestamp", "clicked"])
    t = int(h["timestamp"].max()) + 3600
    cl = h.filter(pl.col("clicked") == 1).sort(["user_id", "timestamp"]).group_by("user_id", maintain_order=True) \
        .agg(pl.col("item_id").tail(20), pl.col("timestamp").tail(20))
    users = h["user_id"].unique().sort().to_numpy()
    rng = np.random.default_rng(0)
    base = np.sort(rng.choice(users, min(n, len(users)), replace=False))
    extra = rng.choice(users, max(0, n - len(users)), replace=True)
    next_id = int(users.max()) + 1
    hh = {u: (i, s) for u, i, s in cl.iter_rows()}
    with open(path, "w") as f:
        for k, src in enumerate(np.r_[base, extra]):
            uid = int(src) if k < len(base) else next_id + k - len(base)
            i, s = hh.get(int(src), ([], []))
            f.write(json.dumps({"request_id": f"chk_{k:07d}", "round": 1, "user_id": uid, "timestamp": t,
                                "history_item_ids": list(map(int, i)), "history_timestamps": list(map(int, s))}) + "\n")
    return len(base) + len(extra), len(extra)


def import_report(log_path, top=8):
    rows = []
    pat = re.compile(r"import time:\s+(\d+)\s+\|\s+(\d+)\s+\|(\s+)(\S+)")
    for line in open(log_path, errors="replace"):
        m = pat.match(line)
        if m and len(m.group(3)) == 1:                 # top-level imports only (nested ones are indented)
            rows.append((int(m.group(2)) / 1e6, m.group(4)))
    rows.sort(reverse=True)
    return sum(r[0] for r in rows), rows[:top]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("sub")
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--data", default=None)
    ap.add_argument("--feedback", default=None)
    ap.add_argument("--n-req", type=int, default=0, help="build N requests from the history instead of dev_requests")
    ap.add_argument("--cores", type=int, default=0)
    ap.add_argument("--no-importtime", action="store_true")
    a = ap.parse_args()
    import sim
    sub = os.path.abspath(a.sub.rstrip("/"))
    name = os.path.basename(sub)
    print(f"== check {sub}")
    problems, warns = [], []
    os.makedirs(os.path.join(WORK, "tmp"), exist_ok=True)

    # 1) format
    if not os.path.isfile(os.path.join(sub, "agent.py")):
        print("FAIL: agent.py missing")
        return 1
    meta = {}
    if os.path.exists(os.path.join(sub, "BUILD.json")):
        meta = json.load(open(os.path.join(sub, "BUILD.json")))
        if meta.get("stub"):
            warns.append(f"stub: requested {meta['requested_rung']}, built {meta['built_rung']}")
    else:
        warns.append("no BUILD.json (not built by venue/run.sh)")
    size, nfile = 0, 0
    for root, _, fs in os.walk(sub):
        for f in fs:
            p = os.path.join(root, f)
            if os.path.islink(p):
                problems.append(f"symlink {os.path.relpath(p, sub)} (copy the file instead)")
                continue
            size += os.path.getsize(p)
            nfile += 1
            if f.endswith(".py"):
                try:
                    py_compile.compile(p, cfile=os.path.join(WORK, "tmp", "pyc_check.pyc"), doraise=True)
                except py_compile.PyCompileError as e:
                    problems.append(f"syntax error in {f}: {e.msg.strip()[:200]}")
    print(f"format: {nfile} files, {size / 1e6:.1f} MB, rung {meta.get('built_rung', '?')}"
          f"{' (requested ' + meta['requested_rung'] + ')' if meta.get('stub') else ''}")
    if problems:
        for p in problems:
            print("FAIL:", p)
        return 1

    # 2) inputs
    limit = float(a.limit or meta.get("limit_s") or 60.0)
    data = a.data or meta.get("data_dir")
    if not data:
        print("FAIL: no data dir (pass --data DIR with history.parquet)")
        return 1
    if not os.path.isfile(os.path.join(data, "history.parquet")) and os.path.isfile(
            os.path.join(data, "public", "history.parquet")):
        data = os.path.join(data, "public")
    hist = os.path.join(data, "history.parquet")
    cw = os.path.join(WORK, "check", name)
    shutil.rmtree(cw, ignore_errors=True)
    os.makedirs(cw)
    req = os.path.join(data, "dev_requests.jsonl")
    if a.n_req or not os.path.exists(req):
        req = os.path.join(cw, "requests.jsonl")
        n, n_clone = synth_requests(hist, a.n_req or 1000, req)
        print(f"requests: N={n} built from the history ({n - n_clone} distinct users"
              f"{f', {n_clone} resampled with replacement under new user ids' if n_clone else ''})")
    else:
        print(f"requests: {req}")
    if a.feedback:
        fb = os.path.abspath(a.feedback)
    else:
        fb = os.path.join(cw, "feedback.parquet")
        sim.empty_feedback().write_parquet(fb)
    # catalogue next to the history is how agents learn the catalogue size: keep the run's inputs together
    cat = os.path.join(data, "catalogue.parquet")
    run_sub = os.path.join(cw, "sub")
    shutil.copytree(sub, run_sub)
    os.environ.pop("PYTHONPATH", None)
    users = {json.loads(x)["user_id"] for x in open(req) if x.strip()}
    if os.path.exists(cat):
        import polars as pl
        n_items = int(pl.read_parquet(cat)["item_id"].max()) + 1
    else:
        import polars as pl
        n_items = int(pl.read_parquet(hist, columns=["item_id"])["item_id"].max()) + 1

    # 3) timed dry run (the gate)
    t = time.monotonic()
    py0 = subprocess.run([sys.executable, "-c", "pass"], capture_output=True)
    start_s = time.monotonic() - t
    out = os.path.join(cw, "offers.csv")
    log = os.path.join(cw, "agent.log")
    el, st = sim.run_agent(run_sub, req, hist, fb, out, limit, a.cores, log)
    got, bad = sim.parse_offers(out, users, n_items)
    cov = len(got) / max(len(users), 1)
    print(f"dry run: status {st}  wall {el:.2f}s of limit {limit:g}s ({el / limit:.0%})  valid offers "
          f"{len(got)}/{len(users)}  invalid lines {bad}  distinct items {len({v[0] for v in got.values()})}  "
          f"(python startup {start_s:.2f}s)  log {log}")
    tail = open(log, errors="replace").read().strip().splitlines()[-4:] if os.path.exists(log) else []
    for ln in tail:
        print("   agent| " + ln[:200])

    # 4) import costs
    if not a.no_importtime and st == "ok":
        os.environ["PYTHONPROFILEIMPORTTIME"] = "1"
        log2 = os.path.join(cw, "agent_importtime.log")
        sim.run_agent(run_sub, req, hist, fb, os.path.join(cw, "offers_importtime.csv"), limit, a.cores, log2)
        os.environ.pop("PYTHONPROFILEIMPORTTIME")
        tot, top = import_report(log2)
        print(f"imports: {tot:.2f}s in top-level imports; top: " + ", ".join(f"{n} {s:.2f}s" for s, n in top))

    # 5) gate
    if not got or not st.startswith("ok"):
        verdict = "FAIL"
        why = f"status {st}, {len(got)} valid offers"
    elif el > 0.5 * limit or cov < 1.0:
        verdict = "WARN"
        why = (f"wall {el:.1f}s > 0.5 x limit ({0.5 * limit:g}s)" if el > 0.5 * limit else "") + \
              (f" coverage {cov:.1%}" if cov < 1.0 else "")
    else:
        verdict, why = "PASS", f"wall {el:.1f}s <= 0.5 x limit, coverage 100%"
    for w in warns:
        print("note:", w)
    print(f"CHECK {verdict}: {name}: {why.strip()}")
    return 1 if verdict == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
