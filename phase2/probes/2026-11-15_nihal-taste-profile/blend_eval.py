"""Count/recency blends on the R3 window split (R4 population) and on full R3 (pre-window history)."""
import json
from pathlib import Path
import numpy as np, polars as pl
ROOT = Path(__file__).resolve().parents[2]
f = pl.scan_parquet(ROOT / "phase-2-round-4-input/feedback_long.parquet")
cat = pl.read_csv(ROOT / "phase-2-round-3-input/catalog.csv")
w0, w1 = json.loads((ROOT / "phase-2-round-3-input/round_config.json").read_text())["window"]
def run(split):
    rnd = f.filter((pl.col("timestamp") >= split) & (pl.col("timestamp") < w1)).collect()
    clk = f.filter((pl.col("timestamp") < split) & (pl.col("clicked") == 1)).select("user_id", "itemID", "timestamp").collect()
    clk = clk.sort("timestamp").with_columns(k=pl.int_range(pl.len()).over("user_id"), K=pl.len().over("user_id"))
    rows = rnd.group_by("event_id").agg(pl.first("user_id"), pl.first("timestamp"), pl.col("itemID").filter(pl.col("clicked") == 1).first().alias("ci")).filter(pl.col("ci").is_not_null())
    res = {}
    for dec in (1.0, 0.9, 0.8, 0.7, 0.5):
        ui = clk.with_columns(wt=pl.lit(dec) ** (pl.col("K") - 1 - pl.col("k"))).group_by("user_id", "itemID").agg(
            pl.col("wt").sum(), pl.len().alias("c").cast(pl.Float64), pl.max("timestamp").cast(pl.Float64).alias("lt"))
        cand = rows.join(ui, on="user_id").join(cat, on="itemID").filter((pl.col("valid_from") <= pl.col("timestamp")) & (pl.col("timestamp") < pl.col("valid_to")))
        for name, e in {f"decay{dec}": pl.col("wt") * 1e10 + pl.col("lt")}.items():
            p = cand.with_columns(sc=e).sort("sc", descending=True).group_by("event_id").first()
            res[name] = p.select("event_id", (pl.col("itemID") == pl.col("ci")).cast(pl.Int8).alias(name))
    last = cand.sort("lt", descending=True).group_by("event_id").first().select("event_id", (pl.col("itemID") == pl.col("ci")).cast(pl.Int8).alias("last"))
    for n, h in res.items():
        j = last.join(h, on="event_id"); d = (j[n].cast(int) - j["last"].cast(int)).to_numpy()
        print(f"   {n:10s} hit {j[n].mean():.4f} vs last {d.mean():+.4f} +- {d.std()/np.sqrt(len(d)):.4f}  (n={len(d)})")
for lab, s in (("R3 pre-window history", w0), ("R3 split day 2", w0 + 2 * 86400), ("R3 split day 3", w0 + 3 * 86400)):
    print("---", lab); run(s)
