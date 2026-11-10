#!/usr/bin/env python3
"""Rung r0lite: popularity with the Python STANDARD LIBRARY ONLY (Plan C: stock Ubuntu python3, PEP 668, no polars,
no numpy, no pip). Build, agent and check need nothing but python3 >= 3.8.

  python3 venue/r0_stdlib.py build DATA_DIR OUT_DIR [--limit S]
  python3 venue/r0_stdlib.py check OUT_DIR --data DATA_DIR [--limit S] [--requests REQ.jsonl]

build: popularity list from whatever DATA_DIR has in text form: *.csv / *.tsv with an item column (item_id / item /
       track_id / song_id) and, if present, a click column (clicked / click / response / label: only rows with 1 count),
       plus the histories in *.jsonl request files. (Parquet cannot be read without packages.)
agent: writes pop.json's top item for every user at once, then the most frequent item among the requests' own recent
       histories (if any), atomically. Same contract as every other agent (phase2/market/ROUNDS.md).
check: fresh process, wall time under the limit (SIGKILL at the limit), one valid line per requested user;
       PASS iff ok, full coverage and wall <= 0.5 x limit.
"""
import argparse
import collections
import csv
import glob
import json
import os
import shutil
import subprocess
import sys
import time

ITEM_COLS = ("item_id", "item", "track_id", "song_id", "itemid")
CLICK_COLS = ("clicked", "click", "response", "label", "y")

AGENT = r'''#!/usr/bin/env python3
"""r0lite agent: stdlib only. Build-time popular item first, then the most frequent recent item in the requests."""
import argparse, collections, json, os, time
t0 = time.time()
_here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
for k in ("--requests", "--history", "--feedback", "--out"):
    ap.add_argument(k, default="")
a = ap.parse_args()
top = json.load(open(os.path.join(_here, "pop.json")))["top"]
req = [json.loads(x) for x in open(a.requests) if x.strip()]


def write(item):
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        f.write("user_id,item_id\n")
        for q in req:
            f.write("%d,%d\n" % (int(q["user_id"]), int(item)))
    os.replace(tmp, a.out)


if top:
    write(top[0])
c = collections.Counter(i for q in req for i in q.get("history_item_ids", [])[-5:])
src = "pop.json"
if c:
    write(c.most_common(1)[0][0])
    src = "request histories"
print("r0lite (%s): %d users in %.2fs" % (src, len(req), time.time() - t0))
'''


def _sniff(path):
    with open(path, newline="", errors="replace") as f:
        head = f.read(4096)
    return "\t" if head.count("\t") > head.count(",") else ","


def unreserve(out):
    """Remove the hidden marker .NAME.reserved that run.sh --round made for this bundle name (if any)."""
    try:
        os.rmdir(os.path.join(os.path.dirname(out), "." + os.path.basename(out) + ".reserved"))
    except OSError:
        pass


def build(a):
    t0 = time.time()
    cnt = collections.Counter()
    used = []
    for p in sorted(glob.glob(os.path.join(a.data, "**", "*.csv"), recursive=True) +
                    glob.glob(os.path.join(a.data, "**", "*.tsv"), recursive=True)):
        with open(p, newline="", errors="replace") as f:
            r = csv.DictReader(f, delimiter=_sniff(p))
            cols = {c.lower(): c for c in (r.fieldnames or [])}
            ic = next((cols[c] for c in ITEM_COLS if c in cols), None)
            cc = next((cols[c] for c in CLICK_COLS if c in cols), None)
            if ic is None:
                continue
            n = 0
            for row in r:
                if cc is None or row[cc].strip() in ("1", "1.0", "true", "True"):
                    try:
                        cnt[int(row[ic])] += 1
                        n += 1
                    except ValueError:
                        pass
            used.append(f"{os.path.relpath(p, a.data)} ({n} rows)")
    for p in sorted(glob.glob(os.path.join(a.data, "**", "*.jsonl"), recursive=True)):
        n = 0
        for x in open(p, errors="replace"):
            try:
                q = json.loads(x)
                for i in q.get("history_item_ids", []):
                    cnt[int(i)] += 1
                    n += 1
            except (ValueError, AttributeError, TypeError):
                pass
        if n:
            used.append(f"{os.path.relpath(p, a.data)} ({n} history items)")
    out = os.path.abspath(a.out.rstrip("/"))
    d = os.path.abspath(a.data)
    if d == out or d.startswith(out + os.sep):
        raise SystemExit(f"refusing: OUT_DIR {out} equals or contains the data dir")
    part = out + ".partial"
    shutil.rmtree(part, ignore_errors=True)
    os.makedirs(part)
    top = [i for i, _ in cnt.most_common(100)]
    json.dump({"top": top, "sources": used}, open(os.path.join(part, "pop.json"), "w"))
    with open(os.path.join(part, "agent.py"), "w") as f:
        f.write(AGENT)
    json.dump({"requested_rung": "r0lite", "built_rung": "r0lite", "stub": False, "data_dir": d, "limit_s": a.limit,
               "built_at_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "sources": used},
              open(os.path.join(part, "BUILD.json"), "w"), indent=1)
    if os.path.isdir(out) and not os.listdir(out):
        os.rmdir(out)                            # an empty folder (older run.sh reserved the name itself)
    if os.path.exists(out):
        shutil.rmtree(out + ".prev", ignore_errors=True)
        os.replace(out, out + ".prev")
    os.replace(part, out)                        # atomic: OUT appears complete (BUILD.json was written last)
    unreserve(out)
    print(f"[r0lite] built {out} in {time.time() - t0:.2f}s; top item {top[0] if top else None}; sources: "
          + ("; ".join(used) or "NONE (the agent will rely on the request histories)"))


def check(a):
    sub = os.path.abspath(a.sub.rstrip("/"))
    work = os.environ.get("VENUE_WORK", os.path.expanduser("~/venue_work"))
    tag = __import__("hashlib").md5(sub.encode()).hexdigest()[:6]
    cw = os.path.join(work, "check", f"lite_{os.path.basename(sub)}_{tag}_{time.strftime('%H%M%S', time.gmtime())}"
                                     f"_{os.getpid()}")      # per invocation: concurrent checks never collide
    shutil.copytree(sub, os.path.join(cw, "sub"))
    req = a.requests
    if not req:
        c = sorted(glob.glob(os.path.join(a.data, "**", "*requests*.jsonl"), recursive=True))
        if not c:
            print("CHECK FAIL: no requests file (pass --requests REQ.jsonl)")
            return 1
        req = c[0]
    users = {json.loads(x)["user_id"] for x in open(req) if x.strip()}
    out = os.path.join(cw, "offers.csv")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    t = time.monotonic()
    p = subprocess.Popen([sys.executable, "agent.py", "--requests", os.path.abspath(req), "--history", "",
                          "--feedback", "", "--out", out], cwd=os.path.join(cw, "sub"), env=env,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        log, _ = p.communicate(timeout=a.limit)
        st = "ok" if p.returncode == 0 else f"exit{p.returncode}"
    except subprocess.TimeoutExpired:
        os.killpg(p.pid, 9)
        log, _ = p.communicate()
        st = "KILL@limit"
    el = time.monotonic() - t
    got, bad = set(), 0
    if os.path.exists(out):
        for k, line in enumerate(open(out).read().splitlines()):
            parts = line.split(",")
            if k == 0 and parts[0] == "user_id":
                continue
            try:
                u = int(parts[0]); int(parts[1])
            except (ValueError, IndexError):
                bad += 1
                continue
            if u in users and u not in got:
                got.add(u)
            else:
                bad += 1
    print(f"dry run: status {st}  wall {el:.2f}s of limit {a.limit:g}s  valid offers {len(got)}/{len(users)}  "
          f"invalid lines {bad}  requests {req}")
    for ln in log.decode(errors="replace").strip().splitlines()[-3:]:
        print("   agent| " + ln[:200])
    if not got or st != "ok":
        v = "FAIL"
    elif el > 0.5 * a.limit or len(got) < len(users):
        v = "WARN"
    else:
        v = "PASS"
    print(f"CHECK {v}: {os.path.basename(sub)} (r0lite, stdlib only)")
    return 1 if v == "FAIL" else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build")
    b.add_argument("data")
    b.add_argument("out")
    b.add_argument("--limit", type=float, default=60.0)
    c = sp.add_parser("check")
    c.add_argument("sub")
    c.add_argument("--data", default=".")
    c.add_argument("--limit", type=float, default=60.0)
    c.add_argument("--requests", default=None)
    a = ap.parse_args()
    sys.exit(build(a) if a.cmd == "build" else check(a))


if __name__ == "__main__":
    main()
