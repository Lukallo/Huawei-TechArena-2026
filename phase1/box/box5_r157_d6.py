#!/usr/bin/env python3
"""R157 box5 lane, DAY-6 FORWARD READ (pre-declared box5 04:52; PREREG_R157 rule 2): the same arm (J40d-K16 net + jb015bu03 + R102 feature cols,
4 seeds) trained on frames < C6 and predicting box5_d6_rows (users' first events after C6).
Source = box5's FINAL R18-K16 cache box/work/i2c_r18_k16/final_* (pipeline features at each block's own cut; block d = events in [C_d, C7)):
  train = final blocks 1-5 restricted to events with e_ts < C6 (no target on or after the test day; 10-row events intact)
  test  = the box5_d6_rows (all inside block 6, features at cut C6), in box5_d6_rows order
Exposure inputs = box/work/box5_j40d/mx_d_ftr (J40d final inputs, rows final_Rtr) on the same rows, + jb015bu03 / R102 per row at its own block cut
(train blocks C1-C5, test C6), same tools / params / conventions as the val run (fresh OUTD per cut; R102 with the MODE=val constants).
STEP=rows  -> box/work/box5_r157_d6/{rows,pos}_b<d>.npy (d 1-5 train blocks, 6 = test), the val-shaped cache dir box/work/box5_r157_d6/c/
STEP=inputs -> mx_e_{tr,va}.npy (after the per-cut feature builds)
"""
import os
import sys

import numpy as np

T0, DAY = 1737331200, 86400; C6 = T0 + 6 * DAY
STEP = sys.argv[1]; O = "box/work/box5_r157_d6/"; C = "box/work/i2c_r18_k16/"; os.makedirs(O + "c", exist_ok=True)
T = np.load("data/train.npz"); R = np.load(C + "final_Rtr.npy").astype(np.int64); ets = T["e_ts"][T["r_ev"]][R]
blk = np.zeros(len(R), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
    blk[s:] = b + 1
d6 = np.load("box/work/box5_r152/box5_d6_rows.npy").astype(np.int64)
if STEP == "rows":
    for d in range(1, 6):
        pos = np.flatnonzero((blk == d) & (ets < C6)); ev = T["r_ev"][R[pos]]
        assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all() and (ets[pos] >= T0 + d * DAY).all()
        np.save(O + f"pos_b{d}.npy", pos); np.save(O + f"rows_b{d}.npy", R[pos]); print("train block", d, len(pos))
    b6 = np.flatnonzero(blk == 6); idx = {r: i for i, r in zip(b6, R[b6])}; pos6 = np.array([idx[r] for r in d6]); assert np.array_equal(R[pos6], d6)
    np.save(O + "pos_b6.npy", pos6); np.save(O + "rows_b6.npy", d6); print("test (d6) rows", len(pos6))
    tr = np.concatenate([np.load(O + f"pos_b{d}.npy") for d in range(1, 6)])
    X = np.load(C + "final_Xtr.npy", mmap_mode="r"); y = np.load(C + "final_ytr.npy")
    c = O + "c/"
    np.save(c + "v_Xtr.npy", np.asarray(X[tr], np.float32)); np.save(c + "v_ytr.npy", y[tr]); np.save(c + "v_Rtr.npy", R[tr])
    np.save(c + "v_Xva.npy", np.asarray(X[pos6], np.float32)); np.save(c + "v_yva.npy", y[pos6]); np.save(c + "v_Rva.npy", d6)
    assert np.array_equal(y[pos6].astype(int), np.load("box/work/box5_r152/box5_d6_y.npy").astype(int))
    np.save(c + "v_pva_lgb.npy", np.load("box/work/box5_r152/box5_d6_base_va.npy"))
    for f in ("meta.npz", "train.npz", "eval.npz"):
        if not os.path.exists(c + f):
            os.symlink(os.path.abspath(C + f), c + f)
    open(c + "v_cols.txt", "w").write(open(C + "final_cols.txt").read()); print("cache dir ready", c)
elif STEP == "inputs":
    tr = [np.load(O + f"pos_b{d}.npy") for d in range(1, 6)]; M = np.load("box/work/box5_j40d/mx_d_ftr.npy", mmap_mode="r"); assert len(M) == len(R)
    cols_tr = []
    for d in range(1, 6):
        f = np.load(O + f"f24_b{d}/r101_f24_b14_bua0.3_jbua0.15_va.npy"); r = np.load(O + f"r102_b{d}.npy"); assert len(f) == len(r) == len(tr[d - 1])
        cols_tr.append(np.c_[np.asarray(M[tr[d - 1]]), f, r])
    f6 = np.load(O + "f24_b6/r101_f24_b14_bua0.3_jbua0.15_va.npy"); r6 = np.load(O + "r102_b6.npy")
    np.save(O + "mx_e_tr.npy", np.vstack(cols_tr).astype(np.float32)); np.save(O + "mx_e_va.npy", np.c_[np.asarray(M[np.load(O + "pos_b6.npy")]), f6, r6].astype(np.float32))
    print("mx_e d6:", np.vstack(cols_tr).shape, len(f6))
