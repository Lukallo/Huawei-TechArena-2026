#!/usr/bin/env python3
"""QUEUE J13 (box1): Russ-YANG wals9_dotavg* / wals8b_* (rg4 frames) + gen_p / gen_dot (gen_<cutoff>) as extra columns
for a box/family.py exposure bag on a lineage dir. Our training rows at block cutoff c (TARGETS=all: first events in
[c, end) + all events in [c, c+1d)) are looked up by rowid in the rg4 frames built at the SAME cutoff c (targets day +
first, end = our end), so every column uses only data before c, as rg built them. Test rows: rg4_<score>_{val,eval}_0.
  python box/j13_rgcols.py val|final DIR    -> DIR/rgcols_{val,final}.npz (Ftr [n_train, k], Ate [n_test, k], names)
Rows absent from the rg frames get NaN (LightGBM's missing branch); coverage is printed per block.
"""
import os
import sys

import numpy as np
import polars as pl

MODE, DIR = sys.argv[1], sys.argv[2]
FEAT = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/data/feat"
TRAIN_CSV = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv"
DAY, T0 = 86400, 1737331200
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); r_ts = T["e_ts"][T["r_ev"]]
if MODE == "val":
    Rtr = np.load(f"{DIR}/v_Rtr.npy"); Rte = np.load(f"{DIR}/v_Rva.npy"); end = T0 + 4 * DAY; test_frame = f"rg4_{end}_val_0"
else:
    Rtr = np.load(f"{DIR}/final_Rtr.npy"); Rte = np.load(f"{DIR}/final_Rev.npy"); end = T0 + 7 * DAY; test_frame = f"rg4_{end}_eval_0"
ets = r_ts[Rtr]; blk = np.zeros(len(Rtr), int); st = np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]
for b, s in enumerate(st):
    blk[s:] = b + 1
rid_tr = pl.scan_csv(TRAIN_CSV, schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"].to_numpy()
pick = lambda cols: [c for c in cols if c.startswith(("wals9_dotavg", "wals8b_"))]
names = None


def cols_at(c, frames):
    global names
    parts = []
    for fr in frames:
        p = f"{FEAT}/{fr}.parquet"
        if os.path.exists(p):
            sch = pl.read_parquet_schema(p); w = pick(list(sch))
            parts.append(pl.read_parquet(p, columns=["rowid"] + w))
    df = pl.concat(parts).unique("rowid", keep="first")
    g = pl.read_parquet(f"{FEAT}/gen_{c}.parquet", columns=["rowid", "gen_p", "gen_dot"])
    df = df.join(g, on="rowid", how="left")
    if names is None:
        names = [x for x in df.columns if x != "rowid"]
    return df.select(["rowid"] + names)


def lookup(df, keys):
    m = pl.DataFrame({"rowid": keys}).join(df, on="rowid", how="left")
    return m.select(names).to_numpy().astype(np.float32)


Ftr = None
for d in np.unique(blk):
    c = T0 + int(d) * DAY; idx = np.flatnonzero(blk == d)
    df = cols_at(c, [f"rg4_{c}_day_{end}", f"rg4_{c}_first_{end}"])
    X = lookup(df, rid_tr[Rtr[idx]].astype(str))
    if Ftr is None:
        Ftr = np.full((len(Rtr), X.shape[1]), np.nan, np.float32)
    Ftr[idx] = X
    print(f"block day {d}: {len(idx):,} rows, rg coverage {1 - np.isnan(X[:, 0]).mean():.4f}", flush=True)
keys_te = (rid_tr[Rte] if MODE == "val" else E["r_rowid"][Rte]).astype(str)
df = cols_at(end, [test_frame]); Ate = lookup(df, keys_te)
print(f"test: {len(Rte):,} rows, rg coverage {1 - np.isnan(Ate[:, 0]).mean():.4f}; columns {names}", flush=True)
np.savez(f"{DIR}/rgcols_{MODE}.npz", Ftr=Ftr, Ate=Ate, names=np.array(names))
print(f"wrote {DIR}/rgcols_{MODE}.npz")
