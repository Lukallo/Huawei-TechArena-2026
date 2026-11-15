"""Compare warm re-offer rules on round-2 and round-3 labels (history = feedback before the window).
Rules mirror venue/solution/solution.py: last, mode2, ratio (c+a)/(s+b), missdecay (c-m*(s-c))/(1+d*since).
Proxy hit = pick == clicked item, rows with a click and >= 1 valid past click. Paired SE vs 'last'.
Also prints the R4 history repeat profile.
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[2]


def run(r, src):
    w0, w1 = json.loads((ROOT / f"phase-2-round-{r}-input/round_config.json").read_text())["window"]
    f = pl.scan_csv(src, schema_overrides={"timestamp": pl.Int64, "clicked": pl.Int8}) if str(src).endswith(".csv") else pl.scan_parquet(src)
    rnd = f.filter((pl.col("timestamp") >= w0) & (pl.col("timestamp") < w1)).collect()
    hist = f.filter(pl.col("timestamp") < w0).collect()
    cat = pl.read_csv(ROOT / f"phase-2-round-{r}-input/catalog.csv")
    clk = hist.filter(pl.col("clicked") == 1)
    ui = clk.group_by("user_id", "itemID").agg(pl.len().alias("c"), pl.max("timestamp").alias("last_t"))
    sh = hist.join(ui.select("user_id", "itemID", "last_t"), on=["user_id", "itemID"], how="inner").group_by("user_id", "itemID").agg(
        pl.len().alias("s"), ((pl.col("timestamp") > pl.col("last_t")) & (pl.col("clicked") == 0)).sum().alias("since"))
    ui = ui.join(sh, on=["user_id", "itemID"], how="left").with_columns(pl.col("s").fill_null(pl.col("c")), pl.col("since").fill_null(0))
    print(f"R{r}: history user-item pairs with c>1: {(ui['c'] > 1).mean():.3f}, mean c {ui['c'].mean():.2f}")
    rows = rnd.group_by("event_id").agg(pl.first("user_id"), pl.first("timestamp"),
                                        pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("ci"))
    rows = rows.filter(pl.col("ci").is_not_null())
    cand = rows.join(ui, on="user_id").join(cat, on="itemID").filter(
        (pl.col("valid_from") <= pl.col("timestamp")) & (pl.col("timestamp") < pl.col("valid_to")))
    cand = cand.with_columns(lt=pl.col("last_t").cast(pl.Float64), c=pl.col("c").cast(pl.Float64),
                             s=pl.col("s").cast(pl.Float64), since=pl.col("since").cast(pl.Float64))
    num = lambda m: pl.col("c") - m * (pl.col("s") - pl.col("c"))
    md = lambda m, d: pl.when(num(m) > 0).then(num(m) / (1 + d * pl.col("since"))).otherwise(num(m))
    rules = {
        "last": pl.col("lt"),
        "mode2": pl.col("c") * 1e10 + pl.col("lt"),
        "ratio_a1_b14": ((pl.col("c") + 1) / (pl.col("s") + 14)) * 1e10 + pl.col("lt") * 1e-3,
        "missdecay_m0.1_d0.1": md(0.1, 0.1) * 1e10 + pl.col("lt") * 1e-3,
        "missdecay_m0.2_d0.1": md(0.2, 0.1) * 1e10 + pl.col("lt") * 1e-3,
        "missdecay_m0.05_d0.3": md(0.05, 0.3) * 1e10 + pl.col("lt") * 1e-3,
        "mode2_unless_since2": pl.when(pl.col("since") >= 2).then(0.0).otherwise(pl.col("c")) * 1e10 + pl.col("lt"),
    }
    hits = {}
    for n, e in rules.items():
        p = cand.with_columns(sc=e).sort("sc", descending=True).group_by("event_id").first()
        hits[n] = p.select("event_id", (pl.col("itemID") == pl.col("ci")).cast(pl.Int8).alias(n))
    base = hits["last"]
    print(f"   rows with click and a valid past click: {base.height}")
    for n in rules:
        j = base.join(hits[n], on="event_id")
        d = (j[n].cast(int) - j["last"].cast(int)).to_numpy()
        print(f"   {n:24s} hit {j[n].mean():.4f}   vs last {d.mean():+.4f} +- {d.std() / np.sqrt(len(d)):.4f}")


if __name__ == "__main__":
    h = pl.scan_parquet(ROOT / "phase-2-round-4-input/feedback_long.parquet").filter(pl.col("clicked") == 1) \
          .group_by("user_id", "itemID").len().collect()
    print(f"R4 history: user-item pairs with c>1: {(h['len'] > 1).mean():.3f}, mean c {h['len'].mean():.2f}")
    run(2, ROOT / "User Clicks/phase-2-round-2-labels.csv")
    run(3, ROOT / "phase-2-round-4-input/feedback_long.parquet")
