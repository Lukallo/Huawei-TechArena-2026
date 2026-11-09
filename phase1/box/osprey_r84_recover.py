#!/usr/bin/env python3
"""osprey: map an R84 run's saved frame-level val predictions (<OUT>/r84<V>_frameval_seed<s>.npy, the frame's 10-row events in
(event, rowid) order) to pool va_rowidx order, for runs that crashed at the final join. Same mapping as osprey_r84.py.
  FRAMES=<dir> VARIANT=<v> SEEDS=0,3 python box/osprey_r84_recover.py"""
import os
import numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
F, V = os.environ["FRAMES"], os.environ.get("VARIANT", "")
d = pl.read_parquet(f"{F}/score_1737676800_val_0.parquet", columns=["rowid", "event"]).sort("event", "rowid")
cnt = d.group_by("event").len(); d = d.filter(pl.col("event").is_in(cnt.filter(pl.col("len") == 10)["event"].implode())).sort("event", "rowid")
rv = d["rowid"].cast(pl.String).to_numpy().astype(str)
P = np.load("adx/pool_rg/pool_r6_rg.npz")
rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy()
keys = rid[P["va_rowidx"]].astype(str)
for s in map(int, os.environ["SEEDS"].split(",")):
    pv = np.load(f"{F}/r84{V}_frameval_seed{s}.npy"); assert len(pv) == len(rv), (len(pv), len(rv))
    pp = pl.DataFrame({"rowid": keys}).join(pl.DataFrame({"rowid": rv, "pred": pv}), on="rowid", how="left")["pred"].to_numpy().astype(float)
    miss = np.isnan(pp).mean(); assert miss < 1e-3; pp = np.where(np.isnan(pp), np.nanmedian(pp), pp)
    np.save(f"{F}/r84{V}_val_seed{s}.npy", pp); print(f"seed {s}: matched {1 - miss:.5f}, pool-order AUC {roc_auc_score(P['y_va'], pp):.5f}")
