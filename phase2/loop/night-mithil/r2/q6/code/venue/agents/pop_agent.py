#!/usr/bin/env python3
"""Venue rung r0: popularity safety net. Every user gets the most-clicked item of the last WINDOW_DAYS of the
history handed in at run time; if that history cannot be read, the list in pop.json (built at submission time) is
used. Contract: phase2/market/ROUNDS.md. Imports: polars only (plus the stdlib)."""
import argparse
import json
import os
import time

t0 = time.time()
_here = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
for k in ("--requests", "--history", "--feedback", "--out"):
    ap.add_argument(k, required=k != "--feedback", default="")
a = ap.parse_args()
cfg = json.load(open(os.path.join(_here, "pop.json")))
with open(a.requests) as f:
    users = [json.loads(x)["user_id"] for x in f if x.strip()]


def write(item):
    tmp = a.out + ".tmp"
    with open(tmp, "w") as f:
        f.write("user_id,item_id\n")
        for u in users:
            f.write(f"{int(u)},{int(item)}\n")
    os.replace(tmp, a.out)


write(cfg["top"][0])                                    # build-time answer first (SIGKILL-proof)
src = "build-time pop.json"
try:
    import polars as pl
    h = pl.read_parquet(a.history, columns=["item_id", "timestamp", "clicked"]).filter(pl.col("clicked") == 1)
    if h.height:
        h = h.filter(pl.col("timestamp") >= h["timestamp"].max() - int(cfg["window_days"] * 86400))
        write(int(h["item_id"].value_counts(sort=True)["item_id"][0]))
        src = f"runtime history, last {cfg['window_days']} days"
except Exception as e:  # keep the build-time answer
    print(f"runtime popularity failed ({type(e).__name__}: {e}); keeping pop.json")
print(f"r0 popularity ({src}): {len(users)} users in {time.time() - t0:.2f}s")
