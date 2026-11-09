#!/usr/bin/env python3
"""R93 val-curve diagnostic: one seed of the rg LightGBM on box1's r84v_ frames, val AUC every 100 rounds up to ROUNDS.
  ARM=base|l63|l255f5 SEED=0 ROUNDS=4000 python box/box3_r93_curve.py   -> box/logs/r93curve_<arm>.log (house n* = val argmax)"""
import glob, json, os, time
import lightgbm as lgb, numpy as np, polars as pl
t0 = time.time(); ARM = os.environ.get("ARM", "base"); FR = "box/work/r87/frames"; META = ["rowid", "event", "user", "clicked"]
P = {k: v for k, v in json.load(open("box/rg_params.json")).items() if not k.startswith("_")}; P.update(num_threads=int(os.environ.get("NT", 16)), metric="auc")
if ARM == "l63": P["num_leaves"] = 63
if ARM == "l255f5": P.update(num_leaves=255, feature_fraction=0.5)
s = int(os.environ.get("SEED", 0)); P.update(seed=s, bagging_seed=s, feature_fraction_seed=s)
D = [pl.read_parquet(p) for p in sorted(glob.glob(f"{FR}/r84v_train_*.parquet"))]; cols = [c for c in D[0].columns if c not in META]
X = np.concatenate([d.select(cols).to_numpy().astype(np.float32) for d in D]); y = np.concatenate([d["clicked"].to_numpy() for d in D]).astype(np.float32); del D
S = pl.read_parquet(glob.glob(f"{FR}/r84v_score_*_val_0.parquet")[0]); Xv = S.select(cols).to_numpy().astype(np.float32); yv = S["clicked"].to_numpy().astype(np.float32)
ev = {}; m = lgb.train(P, lgb.Dataset(X, y), int(os.environ.get("ROUNDS", 4000)), valid_sets=[lgb.Dataset(Xv, yv)],
                       callbacks=[lgb.record_evaluation(ev), lgb.log_evaluation(100)])
a = np.array(ev["valid_0"]["auc"]); print(f"ARM {ARM} seed {s}: val argmax {a.argmax() + 1} AUC {a.max():.5f}; @1200 {a[1199]:.5f}; last {a[-1]:.5f} ({time.time() - t0:.0f}s)", flush=True)
