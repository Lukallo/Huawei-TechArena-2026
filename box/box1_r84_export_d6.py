#!/usr/bin/env python3
"""box1 R84 export: model-ready rg frames (exactly r7_rg_lgbx.py's load(): add_gen + --extra rgxg6 join + add_event_aggs), written as
parquet with rowid, event, user, clicked + feature_cols in r7_rg_lgbx's order, for boxes without the Russ-YANG repo.
  cd jobs/j8 && .venv/bin/python /path/box/r84_export.py val|submit OUTDIR
"""
import os, sys
import polars as pl
mode, out = sys.argv[1], os.path.abspath(sys.argv[2]); os.makedirs(out, exist_ok=True); EX = sys.argv[3] if len(sys.argv) > 3 else "rgxg6"
RG = os.path.join(os.getcwd(), "data", "rg", "repo"); os.chdir(RG); sys.path.insert(0, RG)
import train_lgb as T
from features import feature_cols
SCUT = int(os.environ.get("SCUT", 1737676800))   # box1: score cut (C6 = 1737849600 for the d6 frames)
tr, sc = T.frame_specs(mode, 3, "both", SCUT)
cols = None
for s in tr + [sc]:
    df = T.add_gen(pl.read_parquet(T.frame_path("rg4", *s)), s[0])
    x = pl.read_parquet(T.frame_path(EX, *s)); n0 = len(df); df = df.join(x, on="rowid", how="left"); assert len(df) == n0
    df = T.add_event_aggs(df); c = feature_cols(df); cols = cols or c; assert c == cols
    name = f"{'score' if s == sc else 'train'}_{s[0]}_{s[1]}_{s[2]}.parquet"
    df.select(["rowid", "event", "user", "clicked"] + cols).with_columns(pl.col(cols).cast(pl.Float32)).write_parquet(os.path.join(out, name))
    print(name, df.shape, flush=True)
print("cols", len(cols))
