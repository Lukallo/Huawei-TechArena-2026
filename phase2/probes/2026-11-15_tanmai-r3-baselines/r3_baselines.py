#!/usr/bin/env python3
"""#72 round 3 (W1): simple baselines on a time split inside the round-3 feedback.

  python -I r3_baselines.py ROUND3_INPUT_DIR

Fit = days 0-1 (6-7 Jan), test = day-2 (8 Jan) slates with exactly one click and >= 2 items (Adarsh's W5 split).
Features use only fit-period events: item clicks / impressions, the user's past clicks and past skips (shown, not
clicked). Metrics: slate_acc (top score is the clicked item, random tie-break) and within-slate AUC, user bootstrap SE,
paired vs smoothed CTR. Lane A and decayed CTR are not in this first pass.
"""
import glob
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
DAY = 86400
T0 = 1736121600                     # 6 Jan 00:00 UTC
PRIOR = 20.0


def main():
    d = sys.argv[1]
    # four standalone parquet parts (row-split; each matches SHA256SUMS.txt)
    fb = pl.concat([pl.read_parquet(p) for p in sorted(glob.glob(f"{d}/feedback_long.part*of4.parquet"))])
    fb = fb.rename({"itemID": "item"}).with_columns(pl.col("timestamp").cast(pl.Int64),
                                                    pl.col("clicked").cast(pl.Int8),
                                                    ((pl.col("timestamp") - T0) // DAY).alias("day"))
    fit, te = fb.filter(pl.col("day") < 2), fb.filter(pl.col("day") == 2)
    print(f"rows {fb.height:,}; fit rows {fit.height:,}; test rows {te.height:,}; click rate per row "
          f"{fb['clicked'].mean():.4f}")

    it = fit.group_by("item").agg(pl.col("clicked").sum().alias("clk"), pl.len().alias("imp"))
    g = it["clk"].sum() / it["imp"].sum()
    it = it.with_columns(((pl.col("clk") + PRIOR * g) / (pl.col("imp") + PRIOR)).alias("ctr"))
    pc = fit.filter(pl.col("clicked") == 1).select("user_id", "item").unique().with_columns(pl.lit(1).alias("pastclick"))
    sk = (fit.group_by("user_id", "item").agg(pl.col("clicked").max().alias("c"))
          .filter(pl.col("c") == 0).select("user_id", "item").with_columns(pl.lit(1).alias("skipped")))

    ev = te.group_by("event_id").agg(pl.col("clicked").sum().alias("nc"), pl.len().alias("n"))
    keep = ev.filter((pl.col("nc") == 1) & (pl.col("n") >= 2)).select("event_id")
    t = (te.join(keep, on="event_id").join(it.select("item", "clk", "ctr"), on="item", how="left")
         .join(pc, on=["user_id", "item"], how="left").join(sk, on=["user_id", "item"], how="left")
         .with_columns(pl.col("clk").fill_null(0), pl.col("ctr").fill_null(g),
                       pl.col("pastclick").fill_null(0), pl.col("skipped").fill_null(0)))
    rng = np.random.default_rng(0)
    t = t.with_columns(pl.Series("u", rng.random(t.height)))
    print(f"test slates (one click, >=2 items): {keep.height:,}; users {t['user_id'].n_unique():,}; "
          f"slates with a past-clicked item {t.group_by('event_id').agg(pl.col('pastclick').max())['pastclick'].mean():.3f}; "
          f"clicked item was a past click {t.filter(pl.col('clicked') == 1)['pastclick'].mean():.3f}")

    scores = {
        "uniform": pl.lit(0.0),
        "popularity": pl.col("clk").cast(pl.Float64),
        "ctr": pl.col("ctr"),
        "past-click flag": pl.col("pastclick") + 1e-6 * pl.col("ctr"),
        "ctr x fatigue": pl.col("ctr") * pl.when(pl.col("skipped") == 1).then(0.35).otherwise(1.0),
        "past-click, else ctr x fatigue": pl.col("pastclick") * 10
        + pl.col("ctr") * pl.when(pl.col("skipped") == 1).then(0.35).otherwise(1.0),
    }
    res = {}
    for name, s in scores.items():
        x = t.with_columns((s + 1e-9 * pl.col("u")).alias("s"))
        per = x.group_by("event_id").agg(
            pl.col("user_id").first(),
            (pl.col("s").arg_max() == pl.col("clicked").arg_max()).cast(pl.Float64).alias("acc"),
            ((pl.col("s").filter(pl.col("clicked") == 0) < pl.col("s").filter(pl.col("clicked") == 1).first())
             .mean()).alias("auc")).sort("event_id")
        res[name] = per
    users = res["ctr"]["user_id"].to_numpy()
    uu, inv = np.unique(users, return_inverse=True)
    W = [np.bincount(np.random.default_rng(10 + b).integers(0, len(uu), len(uu)), minlength=len(uu))[inv]
         for b in range(200)]
    se = lambda v: np.std([(w * v).sum() / w.sum() for w in W])  # noqa: E731
    base_acc, base_auc = res["ctr"]["acc"].to_numpy(), res["ctr"]["auc"].to_numpy()
    print(f"\n| scorer | slate_acc | within-slate AUC | d acc vs ctr | d AUC vs ctr |\n|---|---|---|---|---|")
    for name, per in res.items():
        a, u = per["acc"].to_numpy(), per["auc"].to_numpy()
        da, du = a - base_acc, u - base_auc
        print(f"| {name} | {a.mean():.4f} ± {se(a):.4f} | {u.mean():.4f} ± {se(u):.4f} | "
              f"{da.mean():+.4f} ± {se(da):.4f} | {du.mean():+.4f} ± {se(du):.4f} |")


if __name__ == "__main__":
    main()
