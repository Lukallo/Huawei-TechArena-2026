"""Conditional taste checks: click rate by segment, repeat-pick given a click, which history item gets re-picked."""
import json
import sys
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[2]


def run(r):
    w0, w1 = json.loads((ROOT / f"phase-2-round-{r}-input/round_config.json").read_text())["window"]
    lab = pl.scan_csv(ROOT / f"User Clicks/phase-2-round-{r}-labels.csv",
                      schema_overrides={"timestamp": pl.Int64, "clicked": pl.Int8})
    rnd = lab.filter((pl.col("timestamp") >= w0) & (pl.col("timestamp") < w1)).collect()
    hist = lab.filter((pl.col("timestamp") < w0) & (pl.col("clicked") == 1)).select("user_id", "itemID", "timestamp").collect()
    o = {}
    # user history stats per (user,item): count + recency rank + frequency rank
    ui = hist.group_by("user_id", "itemID").agg(pl.len().alias("n"), pl.max("timestamp").alias("last"))
    ui = ui.with_columns(
        rec_rank=pl.col("last").rank("ordinal", descending=True).over("user_id"),
        freq_rank=pl.col("n").rank("min", descending=True).over("user_id"),
        n_hist_items=pl.len().over("user_id"))
    users_h = hist.group_by("user_id").len().rename({"len": "hist_clicks"})
    item_pop = hist.group_by("itemID").len().rename({"len": "pop"}).with_columns(
        pop_rank=pl.col("pop").rank("ordinal", descending=True))

    x = rnd.join(ui, on=["user_id", "itemID"], how="left").join(users_h, on="user_id", how="left") \
           .join(item_pop.select("itemID", "pop_rank"), on="itemID", how="left")
    x = x.with_columns(seen=pl.col("n").is_not_null(), warm=pl.col("hist_clicks").is_not_null())
    ev = x.group_by("event_id").agg(
        pl.first("warm"), pl.first("hist_clicks"), pl.len().alias("slate"),
        (pl.col("clicked").sum() > 0).alias("any"), pl.col("seen").any().alias("has_seen"),
        (pl.col("seen") & (pl.col("clicked") == 1)).any().alias("pick_seen"))
    o["click_rate_all"] = float(ev["any"].mean())
    o["click_rate_by_warm"] = ev.group_by("warm").agg(pl.col("any").mean(), pl.len()).sort("warm").to_dicts()
    o["click_rate_by_slate"] = ev.group_by("slate").agg(pl.col("any").mean(), pl.len()).sort("slate").head(8).to_dicts()
    o["click_rate_by_has_seen_item"] = ev.filter(pl.col("warm")).group_by("has_seen").agg(pl.col("any").mean(), pl.len()).sort("has_seen").to_dicts()
    c = ev.filter(pl.col("any") & pl.col("has_seen"))
    o["P(pick seen | click, seen on slate)"] = float(c["pick_seen"].mean())
    # share of slate that is seen items (baseline for the above)
    o["seen_share_of_slate_items_when_has_seen"] = float(
        x.join(ev.filter(pl.col("has_seen")).select("event_id"), on="event_id")["seen"].mean())
    # history-depth buckets
    ev = ev.with_columns(hb=pl.when(~pl.col("warm")).then(pl.lit("0 cold"))
                         .when(pl.col("hist_clicks") <= 2).then(pl.lit("1-2"))
                         .when(pl.col("hist_clicks") <= 10).then(pl.lit("3-10"))
                         .otherwise(pl.lit("11+")))
    o["click_rate_by_history_depth"] = ev.group_by("hb").agg(pl.col("any").mean(), pl.len()).sort("hb").to_dicts()
    # which history item gets re-picked
    rp = x.filter((pl.col("clicked") == 1) & pl.col("seen"))
    o["repick_recency_rank_dist"] = rp["rec_rank"].clip(upper_bound=6).value_counts().sort("rec_rank").with_columns(
        share=pl.col("count") / pl.col("count").sum()).to_dicts()
    o["repick_freq_rank1_share"] = float((rp["freq_rank"] == 1).mean())
    # within-slate: among seen items, does the more-recent / more-frequent one win?
    s = x.filter(pl.col("seen")).with_columns(
        best_rec=pl.col("rec_rank") == pl.col("rec_rank").min().over("event_id"),
        best_freq=pl.col("n") == pl.col("n").max().over("event_id"),
        nseen=pl.len().over("event_id"))
    s2 = s.filter((pl.col("nseen") >= 2) & (pl.col("clicked") == 1))
    o["multi_seen_events_clicked_seen"] = s2.height
    o["win_most_recent_seen"] = float(s2["best_rec"].mean()) if s2.height else None
    o["win_most_frequent_seen"] = float(s2["best_freq"].mean()) if s2.height else None
    # cold users: popularity of what they pick
    cc = x.filter((pl.col("clicked") == 1) & ~pl.col("warm"))
    wc = x.filter((pl.col("clicked") == 1) & pl.col("warm") & ~pl.col("seen"))
    o["cold_pick_pop_rank_median"] = float(cc["pop_rank"].median()) if cc.height else None
    o["warm_new_item_pick_pop_rank_median"] = float(wc["pop_rank"].median()) if wc.height else None
    o["cold_pick_in_top100"] = float((cc["pop_rank"] <= 100).mean()) if cc.height else None
    # popular item on slate: does the most popular item win (non-seen events)?
    ns = x.join(ev.filter(~pl.col("has_seen") & pl.col("any") & (pl.col("slate") >= 2)).select("event_id"), on="event_id")
    ns = ns.with_columns(top=pl.col("pop_rank") == pl.col("pop_rank").min().over("event_id"))
    w = ns.filter(pl.col("clicked") == 1)
    o["no_seen_events: most_popular_on_slate_wins"] = float(w["top"].mean())
    o["no_seen_events: random_baseline"] = float((1 / ns.group_by("event_id").len()["len"]).mean())
    return o


if __name__ == "__main__":
    out = {r: run(r) for r in [int(a) for a in sys.argv[1:]] or [1, 2, 3]}
    print(json.dumps(out, indent=1, default=str))
