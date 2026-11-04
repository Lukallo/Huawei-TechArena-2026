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
NDAYS = int(os.environ.get("DAYS", 3))   # R170: DAYS=2 at origin C3
tr, sc = T.frame_specs(mode, NDAYS, "both", SCUT)
import numpy as _np
SUB = os.environ.get("SCORE_ROWS")   # R170: restrict the score frame to box3_c3_rows (train.npz row idx) via box5_rg_train_rowid
if SUB:
    _rid = _np.load(os.environ["RG_ROWID"], allow_pickle=True).astype(str); _keep = set(_rid[_np.load(SUB).astype(_np.int64)].tolist())

cols = None
for s in tr + [sc]:
    df = T.add_gen(pl.read_parquet(T.frame_path("rg4", *s)), s[0])
    x = pl.read_parquet(T.frame_path(EX, *s)); n0 = len(df); df = df.join(x, on="rowid", how="left"); assert len(df) == n0
    df = T.add_event_aggs(df); c = feature_cols(df); cols = cols or c; assert c == cols
    if SUB and s == sc:
        n_all = len(df); df = df.filter(pl.col("rowid").is_in(list(_keep)))
        _T = _np.load(os.environ["TRAIN_NPZ"]); _pos = {x: k for k, x in enumerate(_rid.tolist())}; _have = set(_T["r_ev"][[_pos[x] for x in df["rowid"].to_list()]].tolist())
        _sub = _np.load(SUB).astype(_np.int64); _miss = sorted(set(_T["r_ev"][_sub].tolist()) - _have); _frame_ev = set(_T["r_ev"][[_pos[x] for x in pl.read_parquet(T.frame_path("rg4", *s), columns=["rowid"])["rowid"].to_list()]].tolist())
        _tie = all(any(x != e and x in _frame_ev for x in _np.where((_T["e_user"] == _T["e_user"][e]) & (_T["e_ts"] == _T["e_ts"][e]))[0]) for e in _miss)
        assert _tie, "a SCORE_ROWS event missing from the rg score frame is not a same-user same-timestamp tie"   # box2 / mia 10:32 rule
        print(f"score frame restricted to SCORE_ROWS: {n_all:,} -> {len(df):,} rows; {len(_miss)} SCORE_ROWS events absent, all same-user same-ts tie-breaks (consumers median-fill)", flush=True)
    name = f"{'score' if s == sc else 'train'}_{s[0]}_{s[1]}_{s[2]}.parquet"
    df.select(["rowid", "event", "user", "clicked"] + cols).with_columns(pl.col(cols).cast(pl.Float32)).write_parquet(os.path.join(out, name))
    print(name, df.shape, flush=True)
print("cols", len(cols))
