#!/usr/bin/env python3
"""Write a VAL_DAY=4 copy of the competition files, so an outside pipeline runs unchanged on our validation split.

  python box/mksplit.py [OUT=data_v4]
    OUT/train.csv       every train.csv row with timestamp < day-4 cutoff (labels included), original columns
    OUT/evaluation.csv  the r6_rg pool's 479,090 val rows (each user's first event in days 4-7), no 'clicked' column
    OUT/labels.csv      rowid,clicked for those rows (never give this to the outside pipeline)
Checks first that train.csv row i is our npz train row i (same timestamp and click for every row), which is what
lets box/ext2fam.py map rowid-keyed predictions back to the pool's va_rowidx order.
"""
import os
import sys

import numpy as np
import polars as pl

OUT = sys.argv[1] if len(sys.argv) > 1 else "data_v4"
c = 1737331200 + 4 * 86400
T = np.load("data/train.npz"); r_ts = T["e_ts"][T["r_ev"]]; r_click = T["r_click"]
vri = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
os.makedirs(OUT, exist_ok=True)

lf = pl.scan_csv("train.csv", infer_schema=False).with_row_index("i")
chk = lf.select("i", pl.col("timestamp").cast(pl.Int64), pl.col("clicked").cast(pl.Int8)).collect(engine="streaming")
assert len(chk) == len(r_ts), f"train.csv has {len(chk):,} rows, npz {len(r_ts):,}"
assert (chk["timestamp"].to_numpy() == r_ts).all() and (chk["clicked"].to_numpy() == r_click).all(), \
    "train.csv row order differs from data/train.npz"
print(f"row order verified: {len(chk):,} rows")
del chk

lf.filter(pl.col("timestamp").cast(pl.Int64) < c).drop("i").sink_csv(f"{OUT}/train.csv")
va = pl.DataFrame({"i": vri.astype(np.uint32)})
ev = lf.join(va.lazy(), on="i", how="inner").sort("i").collect(engine="streaming")
assert len(ev) == len(vri)
ev.drop("i", "clicked").write_csv(f"{OUT}/evaluation.csv")
ev.select("rowid", "clicked").write_csv(f"{OUT}/labels.csv")
pl.DataFrame({"rowid": ev["rowid"], "i": ev["i"]}).write_csv(f"{OUT}/val_rowids.csv")
print(f"{OUT}: train rows before day 4 + {len(ev):,} val rows ({ev['clicked'].cast(pl.Int8).mean():.4f} ctr); "
      f"labels.csv is for scoring only")
