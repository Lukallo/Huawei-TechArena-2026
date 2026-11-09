#!/usr/bin/env python3
"""box4 L1-D cold-score distillation (pre-registered f00e2e0d) on an L1 twin cache.
Teacher (label-free): t = logit(postU_pclick) of each duplicate row's ORIGINAL full-history row in the SAME training frame.
Duplicate row r >= NR (NR = real rows): j = (r - NR) // 10, s = (r - NR) % 10 -> original real row ev_rows[pick[j], s]
(pick recomputed exactly as box4_l1_crop_twin.py: default_rng(0).choice over the same candidates). Frames = blocks of the
cache's training rows (a new frame starts where the row's event time decreases). Only pairs present in the same frame are used.
Student: LightGBM regression (l2) on the duplicate rows' 141 columns, 31 leaves / min_data 1000 / ff 0.4 / lr 0.03, bagging 0.8 / 1,
lambda_l2 10, FIXED 1000 rounds, seeds 301 / 302 averaged; scored on the cache's scored frame (real rows only, asserted).
  LEG=4|6|7 N_THREADS=24 python box/box4_l1d_distill.py  -> box/work/l1/tw{L}/l1d_{va|d6|ev}.npy
"""
import json
import os
import time

import lightgbm as lgb
import numpy as np

t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)
LEG = int(os.environ["LEG"]); W = f"box/work/l1/tw{LEG}"; NT = int(os.environ.get("N_THREADS", 24))
J = json.load(open(f"{W}/l1_twin.json")); NR = J["n_real_rows"]; assert J.get("aug", "crop") == "crop"
PRE, TE, RTE, TAG = {4: ("v_", "v_Xva", "v_Rva", "va"), 6: ("d6_", "d6_Xva", "d6_Rva", "d6"), 7: ("final_", "final_Xev", "final_Rev", "ev")}[LEG]
DAY, T0 = 86400, 1737331200; C = T0 + LEG * DAY

# pick, exactly as the builder
T = np.load("data/train.npz"); hl = np.diff(T["h_off"])
cand = np.flatnonzero((T["e_ts"] < C) & (hl >= 5))
pick = np.sort(np.random.default_rng(0).choice(cand, int(0.30 * len(cand)), replace=False)); assert len(pick) == J["n_dup"]
ev_rows = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)

cols = open(f"{W}/{PRE}cols.txt").read().split(); jb = cols.index("postU_pclick")
Xtr = np.load(f"{W}/{PRE}Xtr.npy", mmap_mode="r"); Rtr = np.load(f"{W}/{PRE}Rtr.npy")
TW = np.load(f"{W}/train.npz"); ets = TW["e_ts"][TW["r_ev"][Rtr]]
frame = np.r_[0, np.cumsum(np.diff(ets) < 0)]
log(f"leg {LEG}: {len(Rtr):,} training rows in {frame.max() + 1} frames")

dpos = np.flatnonzero(Rtr >= NR); jj = (Rtr[dpos] - NR) // 10; ss = (Rtr[dpos] - NR) % 10
orig = ev_rows[pick[jj], ss]
# position of (frame, real row) among the real training positions
rpos = np.flatnonzero(Rtr < NR); key_r = frame[rpos].astype(np.int64) * NR + Rtr[rpos]
o = np.argsort(key_r); key_s = key_r[o]
key_d = frame[dpos].astype(np.int64) * NR + orig
ix = np.searchsorted(key_s, key_d); ok = (ix < len(key_s)) & (key_s[np.minimum(ix, len(key_s) - 1)] == key_d)
tpos = rpos[o[ix[ok]]]; spos = dpos[ok]
log(f"duplicate rows {len(dpos):,}; paired with their original in the same frame: {ok.sum():,} ({ok.mean():.1%})")
lg = lambda p: np.log(np.clip(p, 1e-7, 1 - 1e-7) / (1 - np.clip(p, 1e-7, 1 - 1e-7)))
t = lg(np.asarray(Xtr[tpos, jb], np.float64)); Xs = np.asarray(Xtr[spos], np.float32)
log(f"teacher logit(postU) mean {t.mean():+.3f} sd {t.std():.3f}; student input postU (cropped) corr with teacher {np.corrcoef(lg(Xs[:, jb]), t)[0, 1]:.3f}")

Xte = np.load(f"{W}/{TE}.npy"); Rte = np.load(f"{W}/{RTE}.npy"); assert int(Rte.max()) < NR
d = lgb.Dataset(Xs, t, feature_name=cols, free_raw_data=False, params={"feature_pre_filter": False})
pred = np.zeros(len(Xte))
for s in (301, 302):
    prm = dict(objective="regression", num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.4, learning_rate=0.03,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=10, verbose=-1, num_threads=NT, seed=s)
    pred += lgb.train(prm, d, 1000).predict(Xte) / 2; log(f"  student seed {s} done")
np.save(f"{W}/l1d_{TAG}.npy", pred.astype(np.float64)); np.save(f"{W}/l1_R{TAG}.npy", Rte)
log(f"L1D_DONE leg {LEG}: pred mean {pred.mean():+.3f} sd {pred.std():.3f}")
