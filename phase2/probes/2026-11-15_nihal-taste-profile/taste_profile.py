"""Behavioural taste profile per round from User Clicks/phase-2-round-N-labels.csv.

Round events = label rows whose timestamp is inside that round's window (the pooled slates).
History = everything in the labels file before the window start.
Usage: .venv/Scripts/python.exe work/taste/taste_profile.py > work/taste/taste_profile.txt
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]
OUT = {}


def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return float("nan")
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def profile(r):
    cfg = json.loads((ROOT / f"phase-2-round-{r}-input/round_config.json").read_text())
    w0, w1 = cfg["window"]
    lab = pl.scan_csv(ROOT / f"User Clicks/phase-2-round-{r}-labels.csv",
                      schema_overrides={"timestamp": pl.Int64, "clicked": pl.Int8})
    # slate position = order within the event
    lab = lab.with_columns(pos=pl.int_range(pl.len()).over("event_id"),
                           slate=pl.len().over("event_id"))
    rnd = lab.filter((pl.col("timestamp") >= w0) & (pl.col("timestamp") < w1)).collect()
    hist = lab.filter(pl.col("timestamp") < w0).filter(pl.col("clicked") == 1) \
              .select("user_id", "itemID", "timestamp").collect()
    cat = pl.read_csv(ROOT / f"phase-2-round-{r}-input/catalog.csv")
    xp = pl.read_csv(ROOT / f"phase-2-round-{r}-input/x_pred.csv")

    ev = rnd.group_by("event_id").agg(pl.col("clicked").sum().alias("nclk"),
                                      pl.len().alias("slate"),
                                      pl.first("user_id"), pl.first("timestamp"))
    clk = rnd.filter(pl.col("clicked") == 1)
    o = {"window": [w0, w1], "x_pred_rows": xp.height, "events": ev.height,
         "events_with_click": int((ev["nclk"] > 0).sum()),
         "clicks": clk.height, "users": ev["user_id"].n_unique(),
         "slate_size": ev["slate"].describe().to_dicts(),
         "slate_size_hist": ev["slate"].value_counts().sort("slate").head(15).to_dicts()}

    # cold vs warm
    hu = set(hist["user_id"].unique().to_list())
    ev = ev.with_columns(warm=pl.col("user_id").is_in(list(hu)))
    o["warm_event_share"] = float(ev["warm"].mean())
    hcnt = hist.group_by("user_id").len()
    o["history_clicks_per_warm_user_median"] = float(hcnt["len"].median()) if hcnt.height else 0

    # position bias
    s3 = rnd.filter(pl.col("clicked") == 1)
    o["click_pos_by_slate"] = (s3.group_by("slate", "pos").len()
                               .with_columns(share=pl.col("len") / pl.col("len").sum().over("slate"))
                               .sort("slate", "pos").filter(pl.col("slate") <= 6).to_dicts())

    # popularity concentration of clicks
    ic = clk.group_by("itemID").len().sort("len", descending=True)
    tot = ic["len"].sum()
    o["distinct_items_clicked"] = ic.height
    o["catalog_items"] = cat.height
    o["top10_share"] = float(ic["len"].head(10).sum() / tot)
    o["top100_share"] = float(ic["len"].head(100).sum() / tot)
    o["top1pct_items_share"] = float(ic["len"].head(max(1, ic.height // 100)).sum() / tot)
    o["gini_clicks"] = gini(ic["len"].to_numpy())
    p = ic["len"].to_numpy() / tot
    o["entropy_bits"] = float(-(p * np.log2(p)).sum())

    # click-through when shown (item win rate), items shown >= 200 times
    shown = rnd.group_by("itemID").agg(pl.len().alias("shown"), pl.col("clicked").sum().alias("won"))
    shown = shown.with_columns(winrate=pl.col("won") / pl.col("shown"))
    o["mean_item_winrate_shown200"] = float(shown.filter(pl.col("shown") >= 200)["winrate"].mean())
    o["top_winners"] = shown.filter(pl.col("shown") >= 500).sort("winrate", descending=True).head(5).to_dicts()

    # freshness: age of item (since valid_from in this round catalog) at click vs at display
    rc = rnd.join(cat, on="itemID", how="left").with_columns(
        age_h=(pl.col("timestamp") - pl.col("valid_from")) / 3600,
        left_h=(pl.col("valid_to") - pl.col("timestamp")) / 3600)
    o["in_catalog_share_shown"] = float(rc["valid_from"].is_not_null().mean())
    fr = rc.filter(pl.col("valid_from").is_not_null()).group_by("clicked").agg(
        pl.col("age_h").median().alias("age_h_med"), pl.col("left_h").median().alias("left_h_med"),
        (pl.col("valid_from") > w0).mean().alias("launched_in_window_share"))
    o["freshness_by_clicked"] = fr.sort("clicked").to_dicts()

    # prior popularity of what was clicked (rank in history clicks)
    hp = hist.group_by("itemID").len().sort("len", descending=True).with_columns(
        hrank=pl.int_range(1, pl.len() + 1))
    cr = clk.join(hp.select("itemID", "hrank"), on="itemID", how="left")
    o["clicked_never_seen_in_history_share"] = float(cr["hrank"].is_null().mean())
    o["clicked_hist_rank_quantiles"] = {q: float(cr["hrank"].drop_nulls().quantile(q)) for q in (0.25, 0.5, 0.75, 0.9)}
    o["clicked_in_hist_top100_share"] = float((cr["hrank"] <= 100).fill_null(False).mean())

    # repeat consumption: user clicks an item they clicked before the window
    uh = hist.select("user_id", "itemID").unique().with_columns(seen=pl.lit(True))
    rep = clk.join(uh, on=["user_id", "itemID"], how="left")
    warm_clk = rep.filter(pl.col("user_id").is_in(list(hu)))
    o["repeat_click_share_warm"] = float(warm_clk["seen"].fill_null(False).mean()) if warm_clk.height else 0
    # repeat shown option: was a previously clicked item even on the slate?
    rs = rnd.join(uh, on=["user_id", "itemID"], how="left").group_by("event_id").agg(
        pl.col("seen").fill_null(False).any().alias("has_seen"),
        (pl.col("seen").fill_null(False) & (pl.col("clicked") == 1)).any().alias("clicked_seen"))
    hs = rs.filter(pl.col("has_seen"))
    o["events_with_seen_item_on_slate"] = hs.height
    o["pick_seen_item_when_available"] = float(hs["clicked_seen"].mean()) if hs.height else None

    # temporal: clicks by hour of day, and by day in window
    o["clicks_by_hour"] = (clk.with_columns(h=(pl.col("timestamp") % 86400) // 3600)
                           .group_by("h").len().sort("h")["len"].to_list())
    o["clicks_by_day"] = (clk.with_columns(d=(pl.col("timestamp") - w0) // 86400)
                          .group_by("d").len().sort("d")["len"].to_list())
    # top-item churn within the window: day-1 top100 vs last-day top100
    d = clk.with_columns(d=(pl.col("timestamp") - w0) // 86400)
    days = sorted(d["d"].unique().to_list())
    t = lambda k: set(d.filter(pl.col("d") == k).group_by("itemID").len().sort("len", descending=True).head(100)["itemID"])
    a, b = t(days[0]), t(days[-1])
    o["top100_jaccard_first_vs_last_day"] = len(a & b) / len(a | b)
    o["_top100_items"] = ic.head(100)["itemID"].to_list()
    return o


if __name__ == "__main__":
    rounds = [int(a) for a in sys.argv[1:]] or [1, 2, 3]
    for r in rounds:
        print(f"... round {r}", file=sys.stderr, flush=True)
        OUT[r] = profile(r)
    tops = {r: set(OUT[r].pop("_top100_items")) for r in OUT}
    for a in OUT:
        for b in OUT:
            if a < b:
                OUT[a][f"top100_jaccard_vs_r{b}"] = len(tops[a] & tops[b]) / len(tops[a] | tops[b])
    print(json.dumps(OUT, indent=1, default=str))
