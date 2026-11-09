#!/usr/bin/env python3
"""R84 GBDT side (box5): CatBoost on box1's model-ready rg frames (r84_ready_val.tar from box/r84_export.py = r7_rg_lgbx.py's load():
rowid, event, user, clicked + the 277 rgxg6 feature_cols in r7 order). Train = the 6 train_<c>_{day,first}_<score> frames stacked,
test = score_<score>_val_0. Params = box1's R77 CatBoost (depth 8, lr 0.06, l2 6, border 128, Bernoulli 0.8, rsm 0.5), iterations
picked on val (od 200, house n* convention). Output in pool val order: OUT/<NAME>_va.npy + _Rva.npy (= pool va_rowidx, train.npz rows),
mapped by rowid through train.csv (row order of data/train.npz; clicked asserted equal to pool y_va).
  D=../box5_dl/r84r/x SEED=0 OUT=box/work/box5_r84 python box/box5_r84_cat.py
"""
import glob
import json
import os
import time

import numpy as np
import polars as pl
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
D, SEED, OUT = os.environ["D"], int(os.environ.get("SEED", 0)), os.environ.get("OUT", "box/work/box5_r84"); os.makedirs(OUT, exist_ok=True)
NAME = os.environ.get("NAME", f"box5_r84cat_s{SEED}")
trf = sorted(glob.glob(f"{D}/train_*_1737676800*.parquet")); tef = glob.glob(f"{D}/score_1737676800_val_0*.parquet")
assert len(trf) == 6 and len(tef) == 1, (trf, tef)
meta = ["rowid", "event", "user", "clicked"]
te = pl.read_parquet(tef[0]); cols = [c for c in te.columns if c not in meta]
xte = te.select(cols).to_numpy().astype(np.float32); yte = te["clicked"].to_numpy().astype(int)
n = [pl.scan_parquet(f).select(pl.len()).collect().item() for f in trf]
X = np.empty((sum(n), len(cols)), np.float32); y = np.empty(sum(n), np.int8); at = 0
for f, k in zip(trf, n):
    p = pl.read_parquet(f); assert [c for c in p.columns if c not in meta] == cols, f
    X[at:at + k] = p.select(cols).to_numpy().astype(np.float32); y[at:at + k] = p["clicked"].to_numpy(); at += k; del p
say(f"train {X.shape} from {len(trf)} frames, test {xte.shape}, {len(cols)} cols, pos rate {y.mean():.4f}")
# pool val order: pool va_rowidx (train.npz rows) -> train.csv rowid -> frame row
P = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = P["va_rowidx"]
rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect(engine="streaming")["rowid"].to_numpy()
assert len(rid) == len(np.load("data/train.npz")["r_ev"]), "train.csv rows != train.npz rows"
pos = pl.DataFrame({"rowid": rid[vri].astype(str)}).join(te.select("rowid").with_row_index("i"), on="rowid", how="left")["i"].to_numpy()
miss = np.isnan(pos.astype(float)); print(f"pool val rows not in the frame: {int(miss.sum())} of {len(vri)} (filled with the median score)", flush=True)
assert miss.mean() < 5e-4; pos = np.where(miss, 0, pos).astype(np.int64)
assert np.array_equal(yte[pos][~miss], P["y_va"].astype(int)[~miss]), "labels differ after the rowid map"
prm = dict(loss_function="Logloss", depth=8, learning_rate=0.06, l2_leaf_reg=6, border_count=128, random_strength=1.0, bootstrap_type="Bernoulli",
           subsample=0.8, rsm=0.5, thread_count=int(os.environ.get("NT", 88)), random_seed=SEED, verbose=250, allow_writing_files=False)
m = CatBoostClassifier(iterations=int(os.environ.get("ITERS", 3000)), eval_metric="AUC", use_best_model=True, od_type="Iter", od_wait=200, **prm)
m.fit(Pool(X, y), eval_set=Pool(xte, yte))
p = m.predict_proba(xte)[:, 1]; nstar = m.get_best_iteration() + 1
say(f"VAL R84cat seed {SEED}: AUC {roc_auc_score(yte, p):.5f} at {nstar} iters")
q = p[pos].copy(); q[miss] = np.median(p); np.save(f"{OUT}/{NAME}_va.npy", q); np.save(f"{OUT}/{NAME}_Rva.npy", vri)
json.dump({"nstar": nstar, "auc": float(roc_auc_score(yte, p))}, open(f"{OUT}/{NAME}_nstar.json", "w"))
imp = m.get_feature_importance(); top = np.argsort(-imp)[:20]
say("top: " + ", ".join(f"{cols[i]} {imp[i]:.1f}" for i in top))
