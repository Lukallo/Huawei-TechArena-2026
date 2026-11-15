from pathlib import Path
import polars as pl
R = Path(__file__).resolve().parents[2]
d = R / "phase-2-round-4-input"
x = pl.read_csv(d / "x_pred.csv"); cat = pl.read_csv(d / "catalog.csv")
clk = pl.scan_parquet(d / "feedback_long.parquet").filter(pl.col("clicked") == 1).collect()
assert clk["timestamp"].max() < x["timestamp"].min()
ui = clk.group_by("user_id", "itemID").agg(pl.len().cast(pl.Float64).alias("c"), pl.max("timestamp").cast(pl.Float64).alias("lt"))
cand = x.join(ui, on="user_id").join(cat, on="itemID").filter((pl.col("valid_from") <= pl.col("timestamp")) & (pl.col("timestamp") < pl.col("valid_to")))
m2 = cand.sort(pl.col("c") * 1e10 + pl.col("lt"), descending=True).group_by("rowid").first().select("rowid", pl.col("itemID").alias("mode2"))
la = cand.sort("lt", descending=True).group_by("rowid").first().select("rowid", pl.col("itemID").alias("last"))
p = pl.read_csv(R / "work/r4/preds_r4_mode2.csv").join(m2, on="rowid", how="left").join(la, on="rowid", how="left")
h = p.filter(pl.col("mode2").is_not_null())
print(f"rows with a valid past click: {h.height}; solution == polars mode2: {(h['itemID'] == h['mode2']).mean():.4f}")
print(f"mode2 differs from 'last' (R3 rule) on {(h['mode2'] != h['last']).mean():.3f} of those rows ({(h['mode2'] != h['last']).sum()})")
mis = h.filter(pl.col("itemID") != pl.col("mode2"))
print("mismatch rows by rowid prefix sample:", mis.head(3).to_dicts())
