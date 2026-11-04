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

T0, DAY = 1737331200, 86400; CD = int(os.environ.get("CUTD", 3)); C3 = T0 + CD * DAY   # R171: CUTD=6 (origin C6); C3 = the origin cut
D = sys.argv[1].rstrip("/") + "/"; args = sys.argv[2:]
T = np.load("data/train.npz"); ets_all = T["e_ts"][T["r_ev"]]
rows = np.load(os.environ.get("ROWS", "../box5_dl/r170/box3_c3_rows.npy")).astype(np.int64); yc3 = np.load(os.environ.get("YF", "../box5_dl/r170/box3_c3_y.npy")).astype(int)
PX = os.environ.get("PFX", "c3_")
R = np.load(D + "final_Rtr.npy").astype(np.int64); ets = ets_all[R]
blk = np.zeros(len(R), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
    blk[s:] = b + 1
assert (ets >= T0 + blk * DAY).all()
# hattori 10:12: guard the block detection itself: exactly 6 blocks, block d's first event in [C_d, C_d + 1 d), time-ordered within each block
assert blk.max() == 6 and set(np.unique(blk)) == set(range(1, 7)), np.unique(blk)
for d in range(1, 7):
    e = ets[blk == d]; assert T0 + d * DAY <= e.min() < T0 + (d + 1) * DAY and (np.diff(e) >= 0).all(), d
tr = np.flatnonzero((blk <= CD - 1) & (ets < C3))
b3 = np.flatnonzero(blk == CD); idx = {r: i for i, r in zip(b3, R[b3])}
missing = [r for r in rows if r not in idx]; assert not missing, f"{len(missing)} test rows not in final block {CD}"
te = np.array([idx[r] for r in rows]); assert np.array_equal(R[te], rows)
assert (ets[tr] < C3).all() and not (set(T["r_ev"][R[tr]].tolist()) & set(T["r_ev"][rows].tolist())), "train / c3 overlap"
ev = T["r_ev"][R[tr]]; assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all(), "train slates broken"
y = np.load(D + "final_ytr.npy"); assert np.array_equal(y[te].astype(int), yc3), "test labels != YF"
if not os.path.exists(D + PX + "Xva.npy"):
    X = np.load(D + "final_Xtr.npy", mmap_mode="r")
    np.save(D + PX + "Xtr.npy", np.asarray(X[tr], np.float32)); np.save(D + PX + "ytr.npy", y[tr]); np.save(D + PX + "Rtr.npy", R[tr])
    np.save(D + PX + "Xva.npy", np.asarray(X[te], np.float32)); np.save(D + PX + "yva.npy", y[te]); np.save(D + PX + "Rva.npy", rows)
    np.save(D + PX + "pva_lgb.npy", np.zeros(len(te), np.float32))
    open(D + PX + "cols.txt", "w").write(open(D + "final_cols.txt").read())
print(f"{D}: {PX} cache: train {len(tr):,} rows (blocks {[(int(b), int((blk[tr] == b).sum())) for b in range(1, CD)]}), test {len(te):,} rows (block {CD})", flush=True)
i = 0
while i < len(args):
    a = args[i]
    if a == "--g6x":
        src, out = args[i + 1].split(":"); z = np.load(src); assert str(z["mode"]) == "final" and np.array_equal(z["Rtr"], R)
        np.savez(out, Ftr=z["Ftr"][tr], Ate=z["Ftr"][te], names=z["names"], Rtr=R[tr], Rte=rows, mode=np.array("val"), cuts=z["cuts"])
        print(f"  g6x {PX} ->", out, z["Ftr"][tr].shape, flush=True); i += 2; continue
    src, out = a.split(":"); M = np.load(src, mmap_mode="r"); assert len(M) == len(R), (src, len(M), len(R))
    np.save(out + f"_{PX}tr.npy", np.asarray(M[tr], np.float32)); np.save(out + f"_{PX}va.npy", np.asarray(M[te], np.float32))
    print(f"  expo {PX} ->", out, M.shape[1], "cols", flush=True); i += 1
