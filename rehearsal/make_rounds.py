#!/usr/bin/env python3
"""Build the 4 rehearsal rounds from the LABELLED Phase 1 train.csv (official format, or make_synth.py output).

Each round: train = all rows before the cut day; test = each user's FIRST event on the cut day (mimics the Phase 1
evaluation selection), labels held back in OUT/.hidden/. Rounds differ by cut day, metric, format and limit.

  python rehearsal/make_rounds.py --train train.csv --out ~/rehearsal_data [--sample-users 0.5]

Run by the box agent BEFORE the window (setup). The operator never opens OUT/.hidden/.
"""
import argparse
import json
import os
import time

import polars as pl

DAY = 86400
# round -> (cut day index from the first train day, test selection, metric, output format, limit seconds)
ROUNDS = {
    1: dict(cut=4, select="first", metric="auc", fmt="rowid_prob", limit_s=300),
    2: dict(cut=5, select="first", metric="auc", fmt="rowid_prob", limit_s=120),
    3: dict(cut=6, select="first", metric="ndcg@10", fmt="event_ranked", limit_s=300),
    4: dict(cut=6, select="all", metric="auc", fmt="rowid_prob", limit_s=60),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--sample-users", type=float, default=1.0, help="keep this share of users (smaller = faster rounds)")
    a = ap.parse_args()
    t0 = time.time()
    lf = pl.scan_csv(a.train, infer_schema=False).with_columns(pl.col("timestamp").cast(pl.Int64),
                                                              pl.col("clicked").cast(pl.Int8))
    if a.sample_users < 1:
        lf = lf.filter((pl.col("user_id").hash(seed=11) % 10_000) < int(a.sample_users * 10_000))
    df = lf.collect(engine="streaming")
    day0 = (df["timestamp"].min() // DAY) * DAY
    df = df.with_columns(((pl.col("timestamp") - day0) // DAY).alias("_day"))
    print(f"loaded {df.height:,} rows, days {df['_day'].min()}..{df['_day'].max()} ({time.time() - t0:.0f}s)")
    os.makedirs(os.path.join(a.out, ".hidden"), exist_ok=True)
    meta = {}
    for r, cfg in ROUNDS.items():
        d = os.path.join(a.out, f"round{r}")
        os.makedirs(d, exist_ok=True)
        tr = df.filter(pl.col("_day") < cfg["cut"]).drop("_day")
        te = df.filter(pl.col("_day") == cfg["cut"])
        if cfg["select"] == "first":
            first = te.group_by("user_id").agg(pl.col("timestamp").min().alias("_t0"),
                                               pl.col("event_id").sort_by("timestamp").first().alias("_ev"))
            te = te.join(first, on="user_id").filter(pl.col("event_id") == pl.col("_ev")).drop("_t0", "_ev")
        te = te.drop("_day")
        tr.write_csv(os.path.join(d, "train.csv"))
        te.drop("clicked").write_csv(os.path.join(d, "test.csv"))
        te.select("rowid", "event_id", "item_id", "clicked").write_csv(os.path.join(a.out, ".hidden", f"round{r}_labels.csv"))
        meta[r] = dict(cfg, n_train=tr.height, n_test=te.height, n_test_events=te["event_id"].n_unique(),
                       test_ctr=round(float(te["clicked"].mean()), 5))
        print(f"round {r}: train {tr.height:,} rows, test {te.height:,} rows / {meta[r]['n_test_events']:,} events")
    with open(os.path.join(a.out, "rounds.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
