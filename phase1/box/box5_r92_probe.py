#!/usr/bin/env python3
"""R92 quick probe (box5): one LightGBM on box1's model-ready rg val frames (277 cols) with / without the r92 columns (ARM=base|r92),
same generic params + seed, rounds by early stopping on val (house n* convention). Pool-order val + pretest happen in the driver.
  ARM=r92 FR=../box5_dl/r84r/x X=box/work/box5_r92 OUT=box/work/box5_r92/probe python box/box5_r92_probe.py
"""
import glob, os, time
import lightgbm as lgb, numpy as np, polars as pl
from sklearn.metrics import roc_auc_score
t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
ARM, FR, XD, OUT = os.environ["ARM"], os.environ["FR"], os.environ["X"], os.environ["OUT"]; os.makedirs(OUT, exist_ok=True)
meta = ["rowid", "event", "user", "clicked"]


def load(f, fid):
    p = pl.read_parquet(f)
    if ARM == "r92":
        x = pl.read_parquet(f"{XD}/r92_{fid}.parquet"); n0 = len(p); p = p.join(x, on="rowid", how="left"); assert len(p) == n0 and p[x.columns[1]].null_count() == 0
    return p


trf = sorted(glob.glob(f"{FR}/train_*_1737676800.parquet")); assert len(trf) == 6
te = load(f"{FR}/score_1737676800_val_0.parquet", "1737676800_val_0"); cols = [c for c in te.columns if c not in meta]
parts = [load(f, "_".join(os.path.basename(f)[:-8].split("_")[1:])) for f in trf]
X = np.vstack([p.select(cols).to_numpy().astype(np.float32) for p in parts]); y = np.concatenate([p["clicked"].to_numpy() for p in parts]); del parts
xte = te.select(cols).to_numpy().astype(np.float32); yte = te["clicked"].to_numpy()
say(f"{ARM}: train {X.shape}, test {xte.shape}")
prm = dict(objective="binary", num_leaves=127, learning_rate=0.05, feature_fraction=0.5, bagging_fraction=0.8, bagging_freq=1, min_data_in_leaf=200,
           lambda_l2=10, verbose=-1, num_threads=int(os.environ.get("NT", 40)), seed=1, metric="auc")
dtr = lgb.Dataset(X, y, free_raw_data=True); dva = lgb.Dataset(xte, yte, reference=dtr)
m = lgb.train(prm, dtr, 3000, valid_sets=[dva], callbacks=[lgb.early_stopping(150, verbose=False), lgb.log_evaluation(200)])
p = m.predict(xte, num_iteration=m.best_iteration); say(f"PROBE {ARM}: best iter {m.best_iteration}, frame AUC {roc_auc_score(yte, p):.5f}")
te.select("rowid").with_columns(pred=pl.Series(p)).write_parquet(f"{OUT}/probe_{ARM}.parquet")
imp = m.feature_importance("gain"); o = np.argsort(-imp)
say("r92 gain share %.3f; top r92: " % (sum(imp[i] for i, c in enumerate(cols) if c.startswith("r92_")) / imp.sum())
    + ", ".join(f"{cols[i]} {imp[i] / imp.sum():.4f}" for i in o if cols[i].startswith("r92_"))[:600])
