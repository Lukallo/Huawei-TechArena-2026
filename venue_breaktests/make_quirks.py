#!/usr/bin/env python3
"""Build quirky variants of a market-format data folder (READINESS C6, data quirks).

    python venue_breaktests/make_quirks.py BASE_DIR OUT_DIR

BASE_DIR holds history.parquet (event_id, user_id, item_id, timestamp, clicked), catalogue.parquet and
dev_requests.jsonl (e.g. a market's public/ folder from `phase2/market/run_round.py init`). Each variant goes to
OUT_DIR/<name>/ with the same three files, changed in one way only. Deterministic (seed 0). Synthetic data only.
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import sys

import numpy as np
import polars as pl

QUIRKS = {
    "q_base": "unchanged (control)",
    "q_strid": "user_id / item_id are strings ('u12', 'i34') in history, catalogue and requests",
    "q_floatid": "user_id / item_id are float64 (as pandas makes them once a NaN appeared)",
    "q_nullitem": "1% of history rows have a null item_id",
    "q_dupusers": "10% of requests repeat an earlier request's user_id",
    "q_emptyhist": "30% of requests have an empty history",
    "q_coldusers": "every request has a user_id never seen in the history (new id space)",
    "q_unseenitem": "requests' histories contain item ids beyond the catalogue (new items, not in catalogue)",
    "q_newcatalogue": "catalogue lists 200 extra new items that have no history at all",
    "q_unsorted": "history rows shuffled (timestamps not sorted)",
    "q_ts_ms": "timestamps in milliseconds (history and requests)",
    "q_ts_datetime": "history timestamp is a tz-aware Datetime (UTC) instead of epoch seconds",
    "q_gap": "the last 3 days of the history removed (clicks end well before the requests)",
    "q_extracols": "extra columns: event_type (play/skip/replay), duration_s, a string column",
    "q_noclicked": "no clicked column (a play log: every row is a positive)",
    "q_noeventid": "no event_id column",
    "q_clicked_bool": "clicked is Boolean, not Int8",
    "q_nocatalogue": "no catalogue.parquet",
    "q_noreqs": "no dev_requests.jsonl",
}


def read_req(d):
    return [json.loads(x) for x in open(os.path.join(d, "dev_requests.jsonl")) if x.strip()]


def write(out, hist, cat, req):
    os.makedirs(out, exist_ok=True)
    hist.write_parquet(os.path.join(out, "history.parquet"))
    if cat is not None:
        cat.write_parquet(os.path.join(out, "catalogue.parquet"))
    if req is not None:
        with open(os.path.join(out, "dev_requests.jsonl"), "w") as f:
            for q in req:
                f.write(json.dumps(q) + "\n")


def make(base, out_root):
    rng = np.random.default_rng(0)
    h0 = pl.read_parquet(os.path.join(base, "history.parquet"))
    c0 = pl.read_parquet(os.path.join(base, "catalogue.parquet"))
    r0 = read_req(base)
    n_items = int(c0["item_id"].max()) + 1
    for name in QUIRKS:
        h, c, r = h0.clone(), c0.clone(), copy.deepcopy(r0)
        if name == "q_strid":
            h = h.with_columns(("u" + pl.col("user_id").cast(pl.Utf8)).alias("user_id"),
                               ("i" + pl.col("item_id").cast(pl.Utf8)).alias("item_id"))
            c = c.with_columns(("i" + pl.col("item_id").cast(pl.Utf8)).alias("item_id"))
            for q in r:
                q["user_id"] = f"u{q['user_id']}"
                q["history_item_ids"] = [f"i{i}" for i in q["history_item_ids"]]
        elif name == "q_floatid":
            h = h.with_columns(pl.col("user_id").cast(pl.Float64), pl.col("item_id").cast(pl.Float64))
            c = c.with_columns(pl.col("item_id").cast(pl.Float64))
            for q in r:
                q["user_id"] = float(q["user_id"])
                q["history_item_ids"] = [float(i) for i in q["history_item_ids"]]
        elif name == "q_nullitem":
            m = rng.random(h.height) < 0.01
            h = h.with_columns(pl.when(pl.Series(m)).then(None).otherwise(pl.col("item_id")).alias("item_id"))
        elif name == "q_dupusers":
            for k in range(1, len(r), 10):
                r[k]["user_id"] = r[k - 1]["user_id"]
        elif name == "q_emptyhist":
            for k in range(0, len(r), 3):
                r[k]["history_item_ids"], r[k]["history_timestamps"] = [], []
        elif name == "q_coldusers":
            top = int(h["user_id"].max()) + 1000
            for k, q in enumerate(r):
                q["user_id"] = top + k
        elif name == "q_unseenitem":
            for k, q in enumerate(r):
                if q["history_item_ids"]:
                    q["history_item_ids"][-1] = n_items + (k % 50)
        elif name == "q_newcatalogue":
            c = pl.DataFrame({"item_id": np.arange(n_items + 200, dtype=np.int64)})
        elif name == "q_unsorted":
            h = h.sample(fraction=1.0, shuffle=True, seed=0)
        elif name == "q_ts_ms":
            h = h.with_columns(pl.col("timestamp") * 1000)
            for q in r:
                q["timestamp"] *= 1000
                q["history_timestamps"] = [t * 1000 for t in q["history_timestamps"]]
        elif name == "q_ts_datetime":
            h = h.with_columns(pl.from_epoch("timestamp", time_unit="s").dt.replace_time_zone("UTC").alias("timestamp"))
        elif name == "q_gap":
            h = h.filter(pl.col("timestamp") < h["timestamp"].max() - 3 * 86400)
        elif name == "q_extracols":
            h = h.with_columns(pl.Series("event_type", rng.choice(["play", "skip", "replay"], h.height)),
                               pl.Series("duration_s", rng.random(h.height) * 300),
                               pl.lit("x").alias("note"))
        elif name == "q_noclicked":
            h = h.filter(pl.col("clicked") == 1).drop("clicked")
        elif name == "q_noeventid":
            h = h.drop("event_id")
        elif name == "q_clicked_bool":
            h = h.with_columns(pl.col("clicked").cast(pl.Boolean))
        elif name == "q_nocatalogue":
            c = None
        elif name == "q_noreqs":
            r = None
        out = os.path.join(out_root, name)
        shutil.rmtree(out, ignore_errors=True)
        write(out, h, c, r)
        with open(os.path.join(out_root, "QUIRKS.tsv"), "a") as f:
            f.write(f"{name}\t{QUIRKS[name]}\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    os.makedirs(sys.argv[2], exist_ok=True)
    if os.path.exists(os.path.join(sys.argv[2], "QUIRKS.tsv")):
        os.remove(os.path.join(sys.argv[2], "QUIRKS.tsv"))
    make(sys.argv[1], sys.argv[2])
    print(f"{len(QUIRKS)} variants in {sys.argv[2]}")
