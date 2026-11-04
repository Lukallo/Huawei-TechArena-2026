#!/usr/bin/env python3
"""R169 horizon test (vincent's pre-registration 09:42 UTC, run by box5; declared deviations box5 09:5x): rg_params LightGBM, FIXED 1200 rounds,
on the rgxg6cv frames (../box5_dl/r6c, cuts C1 / C2 / C3, score = C4 val frame).
  A  = 'day' frames (events in [Ck, Ck+1d)), all columns            A0 = same, minus since_cut / pc_hrs_since_cut
  B  = 'first' frames (first event per user in [Ck, C4), 0-3 d), all columns (dsc ALREADY present: since_cut == pc_hrs_since_cut == (ts - cut) h)
  B0 = same, minus since_cut / pc_hrs_since_cut
Output: box/work/box5_r169/r169_<ARM>_s<SEED>_va.npy in pool va order (adx/pool_rg/pool_r6_rg.npz va_rowidx), + frame AUC @400/800/1200.
  ARM=B SEED=0 NT=12 python box/box5_r169.py
"""
import glob, json, os, time
import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

t0 = time.time(); say = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
ARM, SEED = os.environ["ARM"], int(os.environ.get("SEED", 0)); FR = "../box5_dl/r6c"; OUT = "box/work/box5_r169"; os.makedirs(OUT, exist_ok=True)
o = f"{OUT}/r169_{ARM}_s{SEED}_va.npy"
if os.path.exists(o):
    raise SystemExit(f"exists {o}")
P = json.load(open("box/rg_params.json")); ROUNDS = int(P.pop("_rounds")); P.pop("_seed_keys", None)
P.update(num_threads=int(os.environ.get("NT", 12)), seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED)
meta = ["rowid", "event", "user", "clicked"]; DSC = {"since_cut", "pc_hrs_since_cut"}
kind = "day" if ARM.startswith("A") else "first"
trf = sorted(glob.glob(f"{FR}/rgxg6cv_train_*_{kind}_1737676800.parquet")); assert len(trf) == 3, trf
te = pl.read_parquet(f"{FR}/rgxg6cv_score_1737676800_val_0.parquet")
cols = [c for c in te.columns if c not in meta and not (ARM.endswith("0") and c in DSC)]
assert (ARM.endswith("0")) == (not DSC <= set(cols))
X = np.vstack([pl.read_parquet(f).select(cols).to_numpy().astype(np.float32) for f in trf])
y = np.concatenate([pl.read_parquet(f, columns=["clicked"])["clicked"].to_numpy() for f in trf])
say(f"ARM {ARM} s{SEED}: {kind} frames, train {X.shape}, click rate {y.mean():.4f}, {len(cols)} cols")
m = lgb.train(P, lgb.Dataset(X, y, free_raw_data=True), ROUNDS); del X
xte = te.select(cols).to_numpy().astype(np.float32); yte = te["clicked"].to_numpy()
auc = {n: float(roc_auc_score(yte, m.predict(xte, num_iteration=n))) for n in (400, 800, ROUNDS)}
# raw frame-order prediction first (never lose a trained model to a mapping error)
praw = m.predict(xte); te.select("rowid").with_columns(pred=pl.Series(praw)).write_parquet(o.replace("_va.npy", "_frame.parquet"))
# pool va order; pool rows absent from the rg score frame (70, as R84) get the median prediction (counted, reported)
trid = np.load("box/work/box5_train_rowid.npy"); va = np.load("adx/pool_rg/pool_r6_rg.npz")["va_rowidx"]
mp = pl.DataFrame({"rowid": trid[va], "j": np.arange(len(va))}).join(pl.DataFrame({"rowid": te["rowid"], "pred": praw}), on="rowid", how="left").sort("j")
assert len(mp) == len(va); nmiss = int(mp["pred"].null_count()); assert nmiss <= 100, nmiss
p = mp["pred"].fill_null(float(np.median(praw))).to_numpy()
say(f"pool mapping: {len(va) - nmiss:,} of {len(va):,} pool rows from the frame, {nmiss} median-filled")
np.save(o, p.astype(np.float32)); json.dump({"arm": ARM, "seed": SEED, "n_train": int(len(y)), "n_cols": len(cols), "auc": auc}, open(o.replace("_va.npy", ".json"), "w"))
say(f"ARM {ARM} s{SEED} frame AUC @400 {auc[400]:.5f} @800 {auc[800]:.5f} @{ROUNDS} {auc[ROUNDS]:.5f} -> {o}")
