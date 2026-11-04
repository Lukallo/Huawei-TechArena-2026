#!/usr/bin/env python3
"""box4 R157b (Marsellus 04:45 + mia 04:43 audit): rg residual member, OFF = P7's EXACT offset stack (box3_P7_off_va 95843862), two reads:
 (1) VAL cross-fit (as R157): on the C4 val score frame, per house split rep 0 (rng(0)), train on one side with init 1.7 × OFF_P7,
     RAW tree output on the other side -> out-of-fold member m_va (pool va order).
 (2) FORWARD d6: train on the WHOLE C4 val frame with init 1.7 × OFF_P7, predict RAW trees on the C6 frame
     r84s_train_C6_first_C7 (= the 351,380 box5_d6_rows, mapped by rowid) -> m_d6 (box5_d6_rows order). OFF_C6 is NOT in the member
     (it belongs to the gate's base arms, mia 04:43).
rg recipe = box/rg_params.json (1200 rounds), 277 rgxg6 cols.   SEED=0 NT=8 python box/box4_r157b_fwd.py -> box/work/r157b/m_{va,d6}_s{SEED}.npy
"""
import json
import os

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

SEED = int(os.environ.get("SEED", 0)); K = float(os.environ.get("K", 1.7)); OUT = "box/work/r157b"; os.makedirs(OUT, exist_ok=True)
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); n = len(y); E = n // 10
OFF = np.load("../box4_r98/d6/box3_P7_off_va.npy").astype(np.float64).ravel(); assert len(OFF) == n
rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy()
def frame(path, rows):
    S = pl.read_parquet(path); cols = [c for c in S.columns if c not in ("rowid", "event", "user", "clicked")]
    j = pl.DataFrame({"rowid": rid[rows].astype(str)}).join(S.with_row_index("j").select("rowid", "j"), on="rowid", how="left")["j"]
    miss = j.is_null().to_numpy(); jj = j.fill_null(0).to_numpy().astype(np.int64)
    X = S.select(cols).to_numpy().astype(np.float32)[jj]; X[miss] = np.nan
    return X, S["clicked"].to_numpy()[jj], miss, cols
Xv, yv, mv, cv = frame("box/work/r84v/r84v_score_1737676800_val_0.parquet", Z["va_rowidx"])
assert (yv[~mv] == y[~mv]).all()
r6 = np.load("../box4_r98/d6/box5_d6_rows.npy"); y6 = np.load("../box4_r98/d6/box5_d6_y.npy").astype(int).ravel()
X6, yy6, m6, c6 = frame("box/work/r84s/r84s_train_1737849600_first_1737936000.parquet", r6)
assert c6 == cv, "feature columns differ between the C4 and C6 frames"; assert (yy6[~m6] == y6[~m6]).all()
print(f"R157b seed {SEED}: val rows {n} (missing {int(mv.sum())}), d6 rows {len(r6)} (missing {int(m6.sum())}), {len(cv)} cols", flush=True)
P = json.load(open("box/rg_params.json")); R_ = P.pop("_rounds"); P.pop("_seed_keys")
P.update(seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, num_threads=int(os.environ.get("NT", 8)))
if not os.environ.get("FWD_ONLY"):
    H = np.repeat(np.random.default_rng(0).random(E) < 0.5, 10); m = np.zeros(n)
    for side in (True, False):
        tr = H == side; mdl = lgb.train(P, lgb.Dataset(Xv[tr], y[tr], init_score=K * OFF[tr]), R_); m[~tr] = mdl.predict(Xv[~tr], raw_score=True)
    np.save(f"{OUT}/m_va_s{SEED}.npy", m.astype(np.float32))
# FORWARD: train ONLY on val rows whose event is BEFORE C6 (the C4 val window runs to C7, so its day-6 events ARE d6 rows: 3,973 / 35,138
# d6 events overlap; box4 found the leak at 04:5x and fixed it here). OFF of those rows only.
T_ = np.load("data/train.npz"); C6 = 1737849600; pre6 = T_["e_ts"][T_["r_ev"][Z["va_rowidx"]]] < C6
assert len(set(T_["r_ev"][Z["va_rowidx"]][pre6].tolist()) & set(T_["r_ev"][r6].tolist())) == 0, "forward training still overlaps d6 events"
full = lgb.train(P, lgb.Dataset(Xv[pre6], y[pre6], init_score=K * OFF[pre6]), R_); md6 = full.predict(X6, raw_score=True)
np.save(f"{OUT}/m_d6fix_K{K:g}_s{SEED}.npy", md6.astype(np.float32)); print(f"  forward trained on {int(pre6.sum())} val rows < C6 (of {n})", flush=True)
print(f"  d6 forward (fixed) AUC {roc_auc_score(y6, md6):.5f}", flush=True)
print("R157B_SEED_DONE", flush=True)
