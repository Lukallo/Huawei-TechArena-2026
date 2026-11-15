#!/usr/bin/env python3
"""#105 round 3: index-weighted cold item ranking, per PREREG.md (same dir).

  python cold_idx_r3.py ROUND3_INPUT_DIR

Splits/test set as #72 W1 (phase2/r3rank/w1_hist): S1 fit d0-1 -> test d2, S2 fit d0 -> test d1; one-click slates, >= 2
items. History-free item scores; slate_acc paired vs arm a (click count = shipped COLD_RULE clicks), user bootstrap 200.
"""
import glob
import sys

import numpy as np
import polars as pl

sys.stdout.reconfigure(encoding="utf-8")
DAY, T0, PRIOR = 86400, 1736121600, 20.0


def scores(fit):
    fit = fit.sort("timestamp", "event_id")
    ev = fit.group_by("event_id", maintain_order=True).agg(pl.col("user_id").first(), pl.col("timestamp").first())
    ev = ev.with_columns(pl.int_range(pl.len()).over("user_id").alias("idx"))
    perm = np.random.default_rng(0).permutation(ev["idx"].to_numpy())
    ev = ev.with_columns(pl.Series("idx_shuf", perm))
    f = fit.join(ev.select("event_id", "idx", "idx_shuf"), on="event_id", how="left")
    g = f["clicked"].mean()
    it = f.group_by("item").agg(pl.col("clicked").sum().alias("clk"), pl.len().alias("imp"))
    it = it.with_columns(((pl.col("clk") + PRIOR * g) / (pl.col("imp") + PRIOR)).alias("ctr"))
    for col, tag in (("idx", ""), ("idx_shuf", "_shuf")):
        x = f.with_columns(pl.col(col).clip(0, 100).alias("k"))
        pk = x.group_by("k").agg(pl.col("clicked").sum().alias("c"), pl.len().alias("n"))
        pk = pk.with_columns(((pl.col("c") + 50 * g) / (pl.col("n") + 50)).alias("p"))
        pk = pk.with_columns((1.0 / (pl.col("p") * (1 - pl.col("p")))).alias("w"))
        x = x.join(pk.select("k", "p", "w"), on="k")
        a = x.group_by("item").agg(
            ((pl.col("clicked") * (pl.col(col) + 1.0).sqrt()).sum()).alias("idxpop" + tag),
            ((pl.col("w") * (pl.col("clicked") - pl.col("p"))).sum() / (pl.col("w").sum() + 50)).alias("add" + tag))
        it = it.join(a, on="item", how="left")
    return it, g


def main():
    d = sys.argv[1]
    fb = pl.concat([pl.read_parquet(p) for p in sorted(glob.glob(f"{d}/feedback_long.part*of4.parquet"))])
    fb = fb.rename({"itemID": "item"}).with_columns(pl.col("timestamp").cast(pl.Int64), pl.col("clicked").cast(pl.Int8),
                                                    ((pl.col("timestamp") - T0) // DAY).alias("day"))
    arms = {"a clicks (shipped cold)": "clk", "b ctr p20": "ctr", "c idx-pop sqrt(idx+1)": "idxpop",
            "d additive excess": "add", "e control: idx-pop, shuffled idx": "idxpop_shuf",
            "f control: additive, shuffled idx": "add_shuf"}
    for split, cut in (("S1", 2), ("S2", 1)):
        fit, te = fb.filter(pl.col("day") < cut), fb.filter(pl.col("day") == cut)
        it, g = scores(fit)
        ev = te.group_by("event_id").agg(pl.col("clicked").sum().alias("nc"), pl.len().alias("n"))
        keep = ev.filter((pl.col("nc") == 1) & (pl.col("n") >= 2)).select("event_id")
        nclk = fit.filter(pl.col("clicked") == 1).group_by("user_id").agg(pl.len().alias("h"))
        t = (te.join(keep, on="event_id").join(it, on="item", how="left")
             .with_columns([pl.col(c).fill_null(0.0) for c in ("clk", "idxpop", "add", "idxpop_shuf", "add_shuf")]
                           + [pl.col("ctr").fill_null(g)]))
        t = t.with_columns(pl.Series("u", np.random.default_rng(0).random(t.height)))
        res = {}
        for name, c in arms.items():
            x = t.with_columns((pl.col(c).cast(pl.Float64) + 1e-9 * pl.col("u")).alias("s"))
            res[name] = x.group_by("event_id").agg(
                pl.col("user_id").first(),
                (pl.col("s").arg_max() == pl.col("clicked").arg_max()).cast(pl.Float64).alias("acc")).sort("event_id")
        base = res["a clicks (shipped cold)"]
        users = base["user_id"].to_numpy()
        h = base.select("user_id").join(nclk, on="user_id", how="left")["h"].fill_null(0).to_numpy()
        print(f"\n## {split}: fit days < {cut}, test day {cut}: {len(users):,} slates, {len(set(users)):,} users")
        for gname, mask in (("all", np.ones(len(users), bool)), ("users with 0-5 fit clicks", h <= 5)):
            uu, inv = np.unique(users[mask], return_inverse=True)
            W = [np.bincount(np.random.default_rng(10 + b).integers(0, len(uu), len(uu)), minlength=len(uu))[inv]
                 for b in range(200)]
            se = lambda v: np.std([(w * v).sum() / w.sum() for w in W])  # noqa: E731
            b0 = base["acc"].to_numpy()[mask]
            print(f"\n### {gname}: {mask.sum():,} slates\n| arm | slate_acc | d vs a (clicks) | z |\n|---|---|---|---|")
            for name, per in res.items():
                a = per["acc"].to_numpy()[mask]
                dd, s = (a - b0).mean(), se(a - b0)
                print(f"| {name} | {a.mean():.4f} ± {se(a):.4f} | {dd:+.4f} ± {s:.4f} | {dd / s if s else 0:+.1f} |")
        top_a = it.sort("clk", descending=True)["item"].head(3).to_list()
        print("\n| arm | top-1 same as a | top-3 overlap with a |\n|---|---|---|")
        for name, c in arms.items():
            top = it.sort(c, descending=True)["item"].head(3).to_list()
            print(f"| {name} | {top[0] == top_a[0]} | {len(set(top) & set(top_a))}/3 |")


if __name__ == "__main__":
    main()
