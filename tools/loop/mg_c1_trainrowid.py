"""Rowid strings of the pool val rows (train.csv row order = data/train.npz row order, as convert.py streams it).
Verifies alignment via the clicked column vs r_click on ALL rows and via event-hash grouping on the val rows."""
import sys, time, numpy as np, polars as pl
t0 = time.time()
src = sys.argv[1]; out = sys.argv[2]
T = np.load("data/train.npz"); vri = np.load("C:/Users/luka/magpie_pool/pool_r6_rg.npz")["va_rowidx"]
df = pl.scan_csv(src, infer_schema=False).select(pl.col("rowid"), pl.col("clicked").cast(pl.Int8),
                                               pl.col("event_id").hash(seed=7).alias("ev")).collect(engine="streaming")
print("rows", df.height, len(T["r_click"]), f"{time.time()-t0:.0f}s", flush=True)
assert df.height == len(T["r_click"])
assert np.array_equal(df["clicked"].to_numpy(), T["r_click"]), "clicked mismatch"
evh = df["ev"].to_numpy()[vri]; rev = T["r_ev"][vri]
# same r_ev <-> same event hash (bijection on val rows)
a = np.unique(np.c_[rev, evh.view(np.int64)], axis=0); assert len(a) == len(np.unique(rev)) == len(np.unique(evh))
rid = df["rowid"].to_numpy()[vri].astype("U40")
np.save(out, rid); print("ok", rid[:3], f"{time.time()-t0:.0f}s")
