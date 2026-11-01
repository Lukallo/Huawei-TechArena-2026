"""Round 7: map a Russ-YANG-style submit CSV (rowid keyed) onto our eval order (as r6_rg_ev.py) -> OUT.npy.
  python r7_rg_ev.py SUBMISSION.csv data/OUT_ev.npy
"""
import sys

import numpy as np
import polars as pl

E = np.load("data/eval.npz")
my_rid = E["r_rowid"][np.load("data/final_Rev.npy")]
s = pl.read_csv(sys.argv[1], schema_overrides={"rowid": pl.String})
m = pl.DataFrame({"rowid": my_rid.astype(str)}).join(s, on="rowid", how="left")["predicted_probability"].to_numpy()
miss = np.isnan(m).sum()
print(f"rows {len(m)}, missing {miss}")
assert miss < 1000, "too many eval rows missing"
if len(sys.argv) > 3:   # sanity: within-event Spearman vs a reference eval file
    r = np.load(sys.argv[3]); ev = E["r_ev"][np.load("data/final_Rev.npy")]
    w = pl.DataFrame({"e": ev, "a": m, "b": r}).with_columns(ra=pl.col("a").rank().over("e"), rb=pl.col("b").rank().over("e"))
    print(f"within-event Spearman vs {sys.argv[3]}: {np.corrcoef(w['ra'].to_numpy(), w['rb'].to_numpy())[0, 1]:.4f}")
np.save(sys.argv[2], np.nan_to_num(m, nan=np.nanmean(m)))
print(f"wrote {sys.argv[2]}")
