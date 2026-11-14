#!/usr/bin/env python3
"""Self-contained inference: python predict.py --test TEST.csv --out PREDS.csv [--format rowid_prob|event_ranked]
           [--budget 300] [--safety 30]

Stage 0 = smoothed item CTR (instant), stage 1 = LightGBM. Runs through anytime.py, so a valid file exists within
seconds and is upgraded until the budget runs out. Needs: numpy, polars, lightgbm. Nothing else.
"""
import argparse
import os
import pickle
import sys

import numpy as np
import polars as pl

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import anytime  # noqa: E402
import features as F  # noqa: E402
import gbdt  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--format", default=os.environ.get("OUT_FORMAT", "rowid_prob"), choices=["rowid_prob", "event_ranked"])
    ap.add_argument("--budget", type=float, default=float(os.environ.get("BUDGET_S", os.environ.get("TIME_LIMIT_S", 300))),
                    help="seconds; defaults to $BUDGET_S, else $TIME_LIMIT_S (set by the rehearsal scorer), else 300")
    ap.add_argument("--safety", type=float, default=None,
                    help="seconds kept free; default $SAFETY_S, else min(20, 10%% of the budget)")
    a = ap.parse_args()
    if a.safety is None:
        a.safety = float(os.environ["SAFETY_S"]) if "SAFETY_S" in os.environ else min(20.0, 0.1 * a.budget)
    raw = pickle.load(open(os.path.join(HERE, "stats.pkl"), "rb"))
    st = {"global_ctr": raw["global_ctr"], "item": pl.DataFrame(raw["item"]), "user": pl.DataFrame(raw["user"])}
    X = F.build(F.read(a.test), st)
    M = X.select(F.FEATURES).to_numpy()
    col0 = F.FEATURES.index("item_ctr")
    model = {}

    def load():
        model["m"] = gbdt.load(os.path.join(HERE, "gbdt"))

    stages = [anytime.Stage("item_ctr", lambda x: x[:, col0]),
              anytime.Stage("gbdt", lambda x: gbdt.predict(model["m"], x, raw=False), setup=load)]
    if a.format == "rowid_prob":
        anytime.run_anytime(M, stages, a.out, ids=X["rowid"].to_numpy(), budget_s=a.budget, safety_s=a.safety,
                            header=("rowid", "predicted_probability"), chunk_rows=20_000, snapshot_every_s=10)
    else:
        # ranked format: write a stage-0 ranking at once (valid file from the start), score rows with anytime into a
        # side file, then rewrite the ranking from the best scores available.
        def write_ranked(scores):
            r = (X.select("event_id", "item_id").with_columns(pl.Series("s", scores))
                  .sort(["event_id", "s"], descending=[False, True])
                  .group_by("event_id", maintain_order=True).agg(pl.col("item_id").str.join(" ").alias("item_ids")))
            anytime.write_atomic(a.out, r["event_id"].to_list(), r["item_ids"].to_list(), header=("event_id", "item_ids"))

        write_ranked(M[:, col0])
        side = os.path.join(os.path.dirname(os.path.abspath(a.out)), ".rows_" + os.path.basename(a.out))
        anytime.run_anytime(M, stages, side, ids=np.arange(len(M)), budget_s=a.budget * 0.85, safety_s=a.safety,
                            chunk_rows=20_000, snapshot_every_s=10)
        write_ranked(np.loadtxt(side, delimiter=",", skiprows=1)[:, 1])
        os.remove(side)


if __name__ == "__main__":
    main()
