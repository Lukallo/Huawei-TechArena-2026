#!/usr/bin/env python3
"""Round 7 (box job R3): map rowid-keyed prediction parquets (rowid, pred) onto the r6_rg pool rows.
Several files per side (seeds) are combined as the mean of their ranks (as r6_rg_eval.py does for the choice head).
  python r7_box_map.py POOL.npz TRAIN.csv OUTDIR NAME VAL1.parquet[,VAL2...] EVAL1.parquet[,EVAL2...]
-> OUTDIR/va_NAME.npy (pool va_rowidx order; va_rowidx = row position in train.csv) and OUTDIR/ev_NAME.npy (pool ev_rowid
order). Prints missing rows and val AUC on the pool's y_va.
"""
import os
import sys

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

pool, train_csv, out, name, va_src, ev_src = sys.argv[1:7]
P = np.load(pool)
rid = pl.scan_csv(train_csv, schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
va_rid = rid.to_numpy()[P["va_rowidx"]].astype(str)
ev_rid = P["ev_rowid"].astype(str)


def side(srcs, keys):
    ps = []
    for f in srcs.split(","):
        d = pl.read_parquet(f, columns=["rowid", "pred"])
        p = pl.DataFrame({"rowid": keys}).join(d, on="rowid", how="left")["pred"].to_numpy().astype(float)
        print(f"{f}: rows {len(p)}, missing {np.isnan(p).sum()}")
        ps.append(np.nan_to_num(p, nan=np.nanmean(p)))
    return ps[0] if len(ps) == 1 else np.mean([pl.Series(p).rank().to_numpy() / len(p) for p in ps], 0)


va, ev = side(va_src, va_rid), side(ev_src, ev_rid)
print(f"{name}: val AUC on pool y_va {roc_auc_score(P['y_va'], va):.5f}")
os.makedirs(out, exist_ok=True)
np.save(f"{out}/va_{name}.npy", va.astype(np.float32)); np.save(f"{out}/ev_{name}.npy", ev.astype(np.float32))
print(f"wrote {out}/va_{name}.npy {va.shape} and {out}/ev_{name}.npy {ev.shape}")
