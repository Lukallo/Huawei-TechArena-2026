#!/usr/bin/env python3
"""R170 (two-origin weights): box5's P5 members rebuilt at origin C3, scored on box3_c3_rows (a75a00e6: each user's first event in [C3, C4)).
Leak-safe forward recipe (as R157 d6): from a member's pipeline FINAL cache (block d = rows with features at cut C_d = T0 + d days),
  train = final blocks 1-2 restricted to events with e_ts < C3 (labels strictly before C3, features at each block's own cut)
  test  = box3_c3_rows, located inside final block 3 (features at cut C3), in box3_c3_rows order (asserted; labels == box3_c3_y)
Writes a val-shaped cache with prefix c3_ into the member's DIR (c3_{X,y,R}{tr,va}.npy, c3_cols.txt, c3_pva_lgb.npy = zeros,
print-only placeholder in r5b_slatenet_expo.py), and slices any exposure arrays aligned with final_Rtr into <out>_c3_{tr,va}.npy.
  python box/box5_r170_c3.py <cache dir> [<expo_ftr.npy>:<out prefix> ...] [--g6x <final g6x npz>:<out npz>]
"""
import os
import sys

import numpy as np

T0, DAY = 1737331200, 86400; C3 = T0 + 3 * DAY
D = sys.argv[1].rstrip("/") + "/"; args = sys.argv[2:]
T = np.load("data/train.npz"); ets_all = T["e_ts"][T["r_ev"]]
rows = np.load("../box5_dl/r170/box3_c3_rows.npy").astype(np.int64); yc3 = np.load("../box5_dl/r170/box3_c3_y.npy").astype(int)
R = np.load(D + "final_Rtr.npy").astype(np.int64); ets = ets_all[R]
blk = np.zeros(len(R), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
    blk[s:] = b + 1
assert (ets >= T0 + blk * DAY).all()
# hattori 10:12: guard the block detection itself: exactly 6 blocks, block d's first event in [C_d, C_d + 1 d), time-ordered within each block
assert blk.max() == 6 and set(np.unique(blk)) == set(range(1, 7)), np.unique(blk)
for d in range(1, 7):
    e = ets[blk == d]; assert T0 + d * DAY <= e.min() < T0 + (d + 1) * DAY and (np.diff(e) >= 0).all(), d
tr = np.flatnonzero((blk <= 2) & (ets < C3))
b3 = np.flatnonzero(blk == 3); idx = {r: i for i, r in zip(b3, R[b3])}
missing = [r for r in rows if r not in idx]; assert not missing, f"{len(missing)} c3 rows not in final block 3"
te = np.array([idx[r] for r in rows]); assert np.array_equal(R[te], rows)
assert (ets[tr] < C3).all() and not (set(T["r_ev"][R[tr]].tolist()) & set(T["r_ev"][rows].tolist())), "train / c3 overlap"
ev = T["r_ev"][R[tr]]; assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "train slates broken"
y = np.load(D + "final_ytr.npy"); assert np.array_equal(y[te].astype(int), yc3), "c3 labels != box3_c3_y"
if not os.path.exists(D + "c3_Xva.npy"):
    X = np.load(D + "final_Xtr.npy", mmap_mode="r")
    np.save(D + "c3_Xtr.npy", np.asarray(X[tr], np.float32)); np.save(D + "c3_ytr.npy", y[tr]); np.save(D + "c3_Rtr.npy", R[tr])
    np.save(D + "c3_Xva.npy", np.asarray(X[te], np.float32)); np.save(D + "c3_yva.npy", y[te]); np.save(D + "c3_Rva.npy", rows)
    np.save(D + "c3_pva_lgb.npy", np.zeros(len(te), np.float32))
    open(D + "c3_cols.txt", "w").write(open(D + "final_cols.txt").read())
print(f"{D}: c3 cache: train {len(tr):,} rows (blocks {[(int(b), int((blk[tr] == b).sum())) for b in (1, 2)]}), test {len(te):,} rows (block 3)", flush=True)
i = 0
while i < len(args):
    a = args[i]
    if a == "--g6x":
        src, out = args[i + 1].split(":"); z = np.load(src); assert str(z["mode"]) == "final" and np.array_equal(z["Rtr"], R)
        np.savez(out, Ftr=z["Ftr"][tr], Ate=z["Ftr"][te], names=z["names"], Rtr=R[tr], Rte=rows, mode=np.array("val"), cuts=z["cuts"])
        print("  g6x c3 ->", out, z["Ftr"][tr].shape, flush=True); i += 2; continue
    src, out = a.split(":"); M = np.load(src, mmap_mode="r"); assert len(M) == len(R), (src, len(M), len(R))
    np.save(out + "_c3_tr.npy", np.asarray(M[tr], np.float32)); np.save(out + "_c3_va.npy", np.asarray(M[te], np.float32))
    print("  expo c3 ->", out, M.shape[1], "cols", flush=True); i += 1
