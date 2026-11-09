#!/usr/bin/env python3
"""box1 copy with a d6 mode (score C6). QUEUE J24 (box1): G6 columns (box/box3_g5.py g6_cols) for every Russ-YANG rg4 frame, computed at that frame's own
cutoff (only data before it), keyed by rowid; then merged with the rgx_ exposure frame into rgxg6_ (the --extra of
r7_rg_lgbx.py). Frame specs as Adarsh's r7_expo_frames.py: score - 1/2/3 days x {day, first}, plus the scored frame.
  python box/rgg6_frames.py val|submit
"""
import os
import sys

import numpy as np
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from box3_g5 import g6_cols  # noqa: E402

FEAT = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/data/feat"
TRAIN_CSV = "/home/dcvetkovic/work/nesto/jobs/adarsh-r7-1/data/rg/repo/train.csv"
DAY = 86400; mode = sys.argv[1]; score = {"val": 1737676800, "d6": 1737849600, "c3": 1737590400, "submit": 1737936000}[mode]   # mia 10:03: unknown mode raises   # box1 R84d-d6
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz"))
rid = pl.scan_csv(TRAIN_CSV, schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"]
pos_tr = pl.DataFrame({"rowid": rid, "r": np.arange(len(rid))})
pos_ev = pl.DataFrame({"rowid": E["r_rowid"].astype(str), "r": np.arange(len(E["r_rowid"]))})
NDAYS = int(os.environ.get("DAYS", 3))   # R170: DAYS=2 at origin C3
groups = {score - k * DAY: [("day", score), ("first", score)] for k in range(NDAYS, 0, -1)}
groups[score] = [("val" if mode in ("val", "d6", "c3") else "eval", 0)]
for c, frames in groups.items():
    outs = {f"{FEAT}/rgg6_{c}_{t}_{e}.parquet": (t, e) for t, e in frames}
    if all(os.path.exists(o) for o in outs):
        print(f"skip cutoff {c}"); continue
    ev_side = frames[0][0] == "eval"; S = E if ev_side else T; pos = pos_ev if ev_side else pos_tr
    parts = []
    for t, e in frames:
        fr = pl.read_parquet(f"{FEAT}/rg4_{c}_{t}_{e}.parquet", columns=["rowid"]).join(pos, on="rowid", how="left")
        assert fr["r"].null_count() == 0
        parts.append(fr.with_columns(pl.lit(f"{t}_{e}").alias("fr")))
    df = pl.concat(parts)
    u = df.unique("r").sort("r"); r = u["r"].to_numpy()               # each row once (a row can be in both frames)
    ev = S["r_ev"][r]; o = np.lexsort((r, ev)); r = r[o]; ev = ev[o]    # 10-row events, rows in order
    cols = g6_cols(c, S["r_user"][r], S["r_item"][r], ev, T, E)
    names = sorted(cols); X = pl.DataFrame({"r": r, **{f"g6_{n}": np.asarray(cols[n], np.float32) for n in names}})
    for (t, e), path in zip(frames, outs):
        sub = df.filter(pl.col("fr") == f"{t}_{e}").select("rowid", "r").join(X, on="r", how="left").drop("r")
        sub.write_parquet(path)
        x = pl.read_parquet(f"{FEAT}/rgx_{c}_{t}_{e}.parquet"); n0 = len(x)
        m = x.join(sub, on="rowid", how="left"); assert len(m) == n0 and m[f"g6_{names[0]}"].null_count() == 0
        m.write_parquet(f"{FEAT}/rgxg6_{c}_{t}_{e}.parquet")
        print(f"cutoff {c} {t}: {len(sub):,} rows, {len(names)} g6 cols -> rgg6 + rgxg6", flush=True)
