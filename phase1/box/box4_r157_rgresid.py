#!/usr/bin/env python3
"""box4 R157 (Marsellus 03:55): RESIDUAL rg member on the CLEAN candidate, CROSS-FIT on the val score frame.
Why cross-fit: the candidate's offsets (jb015bu03, gA5c, anti10c, i_limp x i_ctr, t_b14_max, cdm) exist only at C4 / C6 / C7, so they can't
be an init_score on the earlier r84v training frames. Instead, on the val frame (r84v_score_C4, 277 rgxg6 cols, box/rg_params.json):
for each house half split (rng(0) x 2 reps, = every box4 / box1 gate), train on one side with init_score = K * OFF (OFF = the candidate's
offset stack in probit units = candidate − P5's member blend; K 1.7 ~ probit -> logit) and predict the RAW tree output on the other side.
Each rep gives a fully out-of-fold residual member m_rep (pool va order). Gate (ADD on the candidate score, per rep the other rep's m is NOT
used): rep 0 = select, rep 1 = confirm; for side s the g is picked on the OTHER side using m_rep (also OOF there), test delta on side s.
  SEED=0 K=1.7 NT=10 python box/box4_r157_rgresid.py      -> box/work/r157/rgres_K{K}_s{SEED}_rep{0,1}_va.npy
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

SEED = int(os.environ.get("SEED", 0)); K = float(os.environ.get("K", 1.7)); OUT = "box/work/r157"; os.makedirs(OUT, exist_ok=True)
os.environ["BASE"] = "P5"; os.environ.setdefault("CAND", "box5_r95clogit")
for k_, v_ in (("ZD", "../box4_r98/c13s"), ("M", "../box4_r98/c13/m"), ("R89", "../box4_r98/r89")):
    os.environ.setdefault(k_, v_)
Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); n = len(y); E = n // 10
P5 = np.load("../box4_p5/chk_box2_PROBE_P5/box2_PROBE_P5_va.npy").ravel().astype(float)
CAND = np.load("box/work/box4_cand_clean_va.npy").ravel().astype(float)
sys.path.insert(0, "box"); import box4_r98b_offsets as H                               # P5's own offsets (0.07 f24 + 0.02 R102 + r95 split + 0.034 w6b)
OFF = CAND - P5 + (0.07 * H.F24 + 0.02 * H.R102 + H.OFF95)                              # candidate offset stack, probit units
rng = np.random.default_rng(0); halves = [np.repeat(rng.random(E) < 0.5, 10) for _ in range(2)]
rid = pl.scan_csv("train.csv", schema_overrides={"rowid": pl.String}).select("rowid").collect()["rowid"].to_numpy()
S = pl.read_parquet("box/work/r84v/r84v_score_1737676800_val_0.parquet")
cols = [c for c in S.columns if c not in ("rowid", "event", "user", "clicked")]
j = pl.DataFrame({"rowid": rid[Z["va_rowidx"]].astype(str)}).join(S.with_row_index("j").select("rowid", "j"), on="rowid", how="left")["j"]
miss = j.is_null().to_numpy(); jj = j.fill_null(0).to_numpy().astype(np.int64)
X = S.select(cols).to_numpy().astype(np.float32)[jj]; X[miss] = np.nan                  # pool rows absent from the rg frame (70): all-NaN features
assert (S["clicked"].to_numpy()[jj][~miss] == y[~miss]).all(); print(f"pool rows missing from the rg frame: {int(miss.sum())}", flush=True)
P = json.load(open("box/rg_params.json")); R_ = P.pop("_rounds"); P.pop("_seed_keys")
P.update(seed=SEED, bagging_seed=SEED, feature_fraction_seed=SEED, num_threads=int(os.environ.get("NT", 10)))
print(f"R157 rg residual K {K} seed {SEED}: {len(cols)} cols, rows {n}, OFF sd {OFF.std():.4f}, corr(OFF, y-rate) via AUC {roc_auc_score(y, OFF):.4f}", flush=True)
for rp in range(2):
    m = np.zeros(n)
    for side in (True, False):
        tr = halves[rp] == side; te = ~tr
        mdl = lgb.train(P, lgb.Dataset(X[tr], y[tr], init_score=K * OFF[tr]), R_)
        m[te] = mdl.predict(X[te], raw_score=True)
    np.save(f"{OUT}/rgres_K{K:g}_s{SEED}_rep{rp}_va.npy", m.astype(np.float32))
    print(f"  rep {rp}: OOF residual AUC {roc_auc_score(y, m):.5f}, corr with CAND {np.corrcoef(m, CAND)[0, 1]:+.3f}", flush=True)
print("R157_SEED_DONE", flush=True)
