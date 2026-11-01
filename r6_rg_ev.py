"""Round 6, Fable H1: map the Russ-YANG LightGBM submit-mode CSV (rowid keyed) onto our eval order
(eval.npz r_rowid[final_Rev], as r6_team_greedy.py uses) -> data/rglgb_ev.npy.

  python r6_rg_ev.py data/rg/repo/submission_rg_lgb.csv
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
np.save("data/rglgb_ev.npy", np.nan_to_num(m, nan=np.nanmean(m)))
print("wrote data/rglgb_ev.npy")
