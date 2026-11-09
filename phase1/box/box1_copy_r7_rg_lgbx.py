#!/usr/bin/env python3
"""Round 7: Russ-YANG LightGBM (data/rg/repo/train_lgb.py) retrained on its cached rg4 frames, with chosen seeds and
optional extra columns joined by rowid. Same features (--gen --event-aggs), params, rounds and frames as rg_driver1/3;
only the seeds change (their --params cannot set the seed: the loop overwrites it) and, with --extra, more columns.
Matrices are float32 to cut the ~9 GB peak (LightGBM bins the values, so this does not change the science).

  python r7_rg_lgbx.py --mode val    --seeds 1,2 --pred-out data/rg/repo/data/feat/val_pred_rg4s12_1737676800.parquet
  python r7_rg_lgbx.py --mode submit --seeds 1,2 --out data/rg/repo/submission_rg_lgb_s12.csv
  --extra PREFIX   join data/rg/repo/data/feat/PREFIX_<cutoff>_<target>_<end>.parquet (rowid + columns) to every frame
Paths are relative to the repo root; the script runs inside data/rg/repo.
"""
import argparse
import gc
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
RG = os.path.join(ROOT, "data", "rg", "repo")
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=["val", "submit"], default="val")
ap.add_argument("--seeds", default="1,2")
ap.add_argument("--days", type=int, default=3)
ap.add_argument("--val-cutoff", type=int, default=1737676800)
ap.add_argument("--rounds", type=int, default=1200)
ap.add_argument("--tag", default="rg4")
ap.add_argument("--extra", default="")
ap.add_argument("--userprop", action="store_true")
ap.add_argument("--histdisp", action="store_true")
ap.add_argument("--pred-out", default="")
ap.add_argument("--out", default="")
a = ap.parse_args()
pred_out = os.path.abspath(a.pred_out) if a.pred_out else ""
out = os.path.abspath(a.out) if a.out else ""
os.chdir(RG); sys.path.insert(0, RG)

import lightgbm as lgb  # noqa: E402
import polars as pl  # noqa: E402

import train_lgb as T  # noqa: E402
from common import auc, eval_mix_weights  # noqa: E402
from features import feature_cols  # noqa: E402

train_specs, score_spec = T.frame_specs(a.mode, a.days, "both", a.val_cutoff)
specs = train_specs + [score_spec]
for s in specs:
    assert os.path.exists(T.frame_path(a.tag, *s)), f"missing cached frame {T.frame_path(a.tag, *s)}"
t0 = time.time()


def load(s):
    df = T.add_gen(pl.read_parquet(T.frame_path(a.tag, *s)), s[0])
    if a.extra:
        x = pl.read_parquet(T.frame_path(a.extra, *s))
        n0 = len(df); df = df.join(x, on="rowid", how="left"); assert len(df) == n0
        miss = df[x.columns[1]].null_count()
        print(f"  extra {a.extra} {s}: {x.width - 1} cols, missing {miss}", flush=True)
        assert miss == 0, "extra columns do not cover the frame"
    if a.histdisp:   # same order as train_lgb.main: gen, histdisp, (cos), userprop, event aggs
        df = T.add_histdisp(df, s[0])
    if a.userprop:
        df = T.add_userprop(df)
    return T.add_event_aggs(df)


# one frame at a time into a preallocated float32 matrix (holding all frames as polars f64 is what ran out of memory)
n_rows = [pl.scan_parquet(T.frame_path(a.tag, *s)).select(pl.len()).collect().item() for s in train_specs]
te = load(score_spec)
cols = feature_cols(te)
xte = np.empty((len(te), len(cols)), np.float32)
for j, c in enumerate(cols):
    xte[:, j] = te[c].to_numpy()
te = te.select("rowid", "event", "user", "clicked"); gc.collect()
X = np.empty((sum(n_rows), len(cols)), np.float32); y = np.empty(sum(n_rows), np.int8); at = 0
for s, n in zip(train_specs, n_rows):
    p = load(s); assert len(p) == n and feature_cols(p) == cols, "frame columns differ"
    for j, c in enumerate(cols):
        X[at:at + n, j] = p[c].to_numpy()
    y[at:at + n] = p["clicked"].to_numpy(); at += n
    del p; gc.collect()
print(f"train {len(X):,} rows, test {len(xte):,} rows, {len(cols)} features ({time.time() - t0:.0f}s)", flush=True)
dtr = lgb.Dataset(X, y, feature_name=cols, free_raw_data=True)
dtr.construct(); del X; gc.collect()
print(f"dataset built ({time.time() - t0:.0f}s)", flush=True)
preds = []
for seed in [int(s) for s in a.seeds.split(",")]:
    params = {**T.PARAMS, "seed": seed, "bagging_seed": seed, "feature_fraction_seed": seed}
    m = lgb.train(params, dtr, a.rounds)
    p = m.predict(xte); preds.append(p)
    if a.mode == "val":
        print(f"seed {seed}: val AUC {auc(te['clicked'].to_numpy(), p):.5f} ({time.time() - t0:.0f}s)", flush=True)
    else:
        print(f"seed {seed} trained ({time.time() - t0:.0f}s)", flush=True)
p = np.mean(preds, 0)
if a.mode == "val":
    events = pl.read_parquet("data/events.parquet")
    w = te.select("event").join(eval_mix_weights(events, te["event"].unique()), on="event", how="left")["w"].to_numpy()
    print(f"bag AUC {auc(te['clicked'].to_numpy(), p):.5f}  eval-mix {auc(te['clicked'].to_numpy(), p, w):.5f}")
    imp = sorted(zip(m.feature_importance("gain"), cols), reverse=True)
    print("top features by gain:", ", ".join(f"{c}={v:.0f}" for v, c in imp[:20]))
    te.select("rowid", "event", "user", "clicked").with_columns(pred=pl.Series(p)).write_parquet(pred_out)
    print(f"wrote {pred_out}")
else:
    te.select("rowid").with_columns(predicted_probability=pl.Series(np.clip(p, 0, 1))).write_csv(out, float_precision=6)
    print(f"wrote {out}")
