import json, sys
from pathlib import Path
import polars as pl
ROOT = Path(__file__).resolve().parents[2]
for r in (1, 2, 3):
    w0, w1 = json.loads((ROOT/f"phase-2-round-{r}-input/round_config.json").read_text())["window"]
    lab = pl.scan_csv(ROOT/f"User Clicks/phase-2-round-{r}-labels.csv", schema_overrides={"timestamp": pl.Int64, "clicked": pl.Int8})
    rnd = lab.filter((pl.col("timestamp") >= w0) & (pl.col("timestamp") < w1)).collect()
    hist = lab.filter((pl.col("timestamp") < w0) & (pl.col("clicked") == 1)).collect()
    ui = hist.group_by("user_id", "itemID").agg(pl.len().alias("n"))
    x = rnd.join(ui, on=["user_id", "itemID"], how="inner")
    x = x.with_columns(mx=pl.col("n").max().over("event_id"), nmax=(pl.col("n") == pl.col("n").max().over("event_id")).sum().over("event_id"), k=pl.len().over("event_id"))
    strict = x.filter((pl.col("k") >= 2) & (pl.col("nmax") == 1))  # unique most-frequent seen item on slate
    ev_click = strict.group_by("event_id").agg((pl.col("clicked") == 1).any().alias("c"), ((pl.col("clicked") == 1) & (pl.col("n") == pl.col("mx"))).any().alias("w"), pl.first("k"))
    e = ev_click.filter(pl.col("c"))
    print(f"R{r}: user-item pairs with n>1 = {(ui['n']>1).mean():.3f}; mean n = {ui['n'].mean():.2f}; "
          f"events w/ unique top-freq seen item & a seen click = {e.height}; top-freq wins = {e['w'].mean():.3f}; "
          f"baseline 1/k = {(1/e['k']).mean():.3f}")
    # does repeat count raise the win share? clicked seen items by n
    t = x.group_by(pl.col("n").clip(upper_bound=5)).agg(pl.col("clicked").mean().alias("winrate_when_shown"), pl.len()).sort("n")
    print("   win rate of a seen item when shown, by past clicks n:", [(a, round(b, 3), c) for a, b, c in t.rows()])
