#!/usr/bin/env python3
"""Build the 4 rehearsal rounds from the LABELLED Phase 1 train.csv (official format, or make_synth.py output).

Each round: train = all rows before the cut day; test = each user's FIRST event in the test window (the Phase 1
evaluation selection: one event per user, so no test row's history can reveal another test row's label).
Rounds differ by cut day, test window, metric, format and limit.

  python rehearsal/make_rounds.py --train train.csv --out ~/rehearsal_data [--sample-users 0.25]   # build (agent)
  python rehearsal/make_rounds.py --out ~/rehearsal_data --release N                               # hand out round N

Later rounds' TRAIN files contain earlier rounds' test labels, so every round is built into OUT/.hidden/rounds/ and
only copied to OUT/roundN/ by --release N at hand-out time. The operator never opens OUT/.hidden/.
"""
import argparse
import json
import os
import shutil
import time

import polars as pl

DAY = 86400
# round -> (cut day index from the first train day, test selection, metric, output format, limit seconds)
ROUNDS = {
    1: dict(cut=4, select="first", metric="auc", fmt="rowid_prob", limit_s=300),
    2: dict(cut=5, select="first", metric="auc", fmt="rowid_prob", limit_s=120),
    3: dict(cut=6, select="first", metric="ndcg@10", fmt="event_ranked", limit_s=300),
    # R4: selection change: first event per user over a 2-day window (like Phase 1's "first event after the cutoff")
    4: dict(cut=5, days=2, select="first", metric="auc", fmt="rowid_prob", limit_s=60),
}


def release(out, r):
    src = os.path.join(out, ".hidden", "rounds", f"round{r}")
    dst = os.path.join(out, f"round{r}")
    if os.path.exists(dst):
        raise SystemExit(f"{dst} already released")
    shutil.copytree(src, dst)
    print(f"released round {r} -> {dst}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--release", type=int, default=0, help="copy round N from .hidden/rounds to OUT/roundN (hand-out)")
    ap.add_argument("--sample-users", type=float, default=1.0, help="keep this share of users (smaller = faster rounds)")
    a = ap.parse_args()
    if a.release:
        return release(a.out, a.release)
    assert a.train, "--train is required to build rounds"
    t0 = time.time()
    lf = pl.scan_csv(a.train, infer_schema=False).with_columns(pl.col("timestamp").cast(pl.Int64),
                                                              pl.col("clicked").cast(pl.Int8))
    if a.sample_users < 1:
        lf = lf.filter((pl.col("user_id").hash(seed=11) % 10_000) < int(a.sample_users * 10_000))
    df = lf.collect(engine="streaming")
    day0 = (df["timestamp"].min() // DAY) * DAY
    df = df.with_columns(((pl.col("timestamp") - day0) // DAY).alias("_day"))
    print(f"loaded {df.height:,} rows, days {df['_day'].min()}..{df['_day'].max()} ({time.time() - t0:.0f}s)")
    days = set(df["_day"].unique().to_list())
    for r, cfg in ROUNDS.items():  # validate everything before writing anything
        need = set(range(cfg["cut"], cfg["cut"] + cfg.get("days", 1))) | set(range(cfg["cut"]))
        if not need <= days:
            raise SystemExit(f"round {r}: missing days {sorted(need - days)} in the data")
    for dd in sorted(days):
        n = df.filter(pl.col("_day") == dd).height
        print(f"  day {dd}: {n:,} rows")
    os.makedirs(os.path.join(a.out, ".hidden", "rounds"), exist_ok=True)
    os.chmod(os.path.join(a.out, ".hidden"), 0o700)
    meta = {}
    for r, cfg in ROUNDS.items():
        d = os.path.join(a.out, ".hidden", "rounds", f"round{r}")
        os.makedirs(d, exist_ok=True)
        tr = df.filter(pl.col("_day") < cfg["cut"]).drop("_day")
        te = df.filter(pl.col("_day").is_between(cfg["cut"], cfg["cut"] + cfg.get("days", 1) - 1))
        if cfg["select"] == "first":  # ties on timestamp broken by event_id, so the choice is deterministic
            first = te.group_by("user_id").agg(pl.col("event_id").sort_by(["timestamp", "event_id"]).first().alias("_ev"))
            te = te.join(first, on="user_id").filter(pl.col("event_id") == pl.col("_ev")).drop("_ev")
        te = te.drop("_day")
        tr.write_csv(os.path.join(d, "train.csv"))
        te.drop("clicked").write_csv(os.path.join(d, "test.csv"))
        te.select("rowid", "event_id", "item_id", "clicked").write_csv(os.path.join(a.out, ".hidden", f"round{r}_labels.csv"))
        meta[r] = dict(cfg, n_train=tr.height, n_test=te.height, n_test_events=te["event_id"].n_unique(),
                       test_ctr=round(float(te["clicked"].mean()), 5))
        print(f"round {r}: train {tr.height:,} rows, test {te.height:,} rows / {meta[r]['n_test_events']:,} events")
    with open(os.path.join(a.out, "rounds.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s -> {a.out}  (hand out with --release N)")


if __name__ == "__main__":
    main()
