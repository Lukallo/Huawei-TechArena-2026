#!/usr/bin/env python3
"""QUEUE J40e / Q49, cheap form (box1): WALS rank-16 factors (Russ-YANG wals.py, din_wals cells: alpha 600, beta 1000)
fitted at EACH rg4 frame's cutoff (impressions/clicks strictly before it), scored for that frame's rows; columns
w16_dot, w16_dev (dot - event max), w16_rk (within-event rank / n) keyed by rowid; merged with rgxg6_ into rgxg6w16_
(the --extra of r7_rg_lgbx.py). Run inside the hw_comp repo:  cd <repo> && python box/rgw16_frames.py <cutoff>
"""
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, ".")
from common import load_tables  # noqa: E402
from features import Context  # noqa: E402
from wals import wals  # noqa: E402

c = int(sys.argv[1]); F = "data/feat"; DAY = 86400
frames = [(t, e) for e in (1737676800, 1737936000) for t in ("day", "first") if c < e and os.path.exists(f"{F}/rg4_{c}_{t}_{e}.parquet")]
frames += [(t, 0) for t in ("val", "eval") if os.path.exists(f"{F}/rg4_{c}_{t}_0.parquet")]
todo = [(t, e) for t, e in frames if not os.path.exists(f"{F}/rgxg6w16_{c}_{t}_{e}.parquet") and os.path.exists(f"{F}/rgxg6_{c}_{t}_{e}.parquet")]
if not todo:
    print(f"cutoff {c}: nothing to do ({frames})"); sys.exit(0)
rows, events = load_tables(); ctx = Context(rows, events)
n_items, n_users = int(ctx.rows["item"].max()) + 1, int(ctx.events["user"].max()) + 1
path = f"{F}/w16_{c}.npz"
if os.path.exists(path):
    z = np.load(path); u, v = z["u"], z["v"]
else:
    u, v = wals(ctx.clicks.filter(pl.col("ts") < c), ctx.rows.filter(pl.col("ts") < c), n_users, n_items, 16, 600.0, 1000.0)
    np.savez(path, u=u, v=v)
for t, e in todo:
    fr = pl.read_parquet(f"{F}/rg4_{c}_{t}_{e}.parquet", columns=["rowid", "event", "user", "item"])
    dot = np.einsum("ij,ij->i", u[fr["user"].to_numpy()], v[fr["item"].to_numpy()]).astype(np.float32)
    df = fr.select("rowid", "event").with_columns(pl.Series("w16_dot", dot))
    df = df.with_columns((pl.col("w16_dot") - pl.col("w16_dot").max().over("event")).alias("w16_dev"),
                         (pl.col("w16_dot").rank().over("event") / pl.len().over("event")).cast(pl.Float32).alias("w16_rk")).drop("event")
    x = pl.read_parquet(f"{F}/rgxg6_{c}_{t}_{e}.parquet"); n0 = len(x)
    m = x.join(df, on="rowid", how="left"); assert len(m) == n0 and m["w16_dot"].null_count() == 0
    m.write_parquet(f"{F}/rgxg6w16_{c}_{t}_{e}.parquet"); print(f"cutoff {c} {t}_{e}: {n0:,} rows -> rgxg6w16", flush=True)
