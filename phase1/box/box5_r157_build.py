#!/usr/bin/env python3
"""R157 box5 lane, inputs (pre-registered arm, box/final/PREREG_R157.md): J40d-K16 MNL-net exposure inputs mx_d (box/work/box5_j40d/mx_d_{tr,va})
+ 2 columns per row, each computed at that row's OWN block cut (K16 v_Rtr blocks = all train events in [C_d, C4), d = 1..3; val rows = v_Rva at C4):
  jb015bu03  tools/loop/mg_r101_f24pp.py CUTDAY=d ROWS=<block rows> BUA=0.3 JBUA=0.15 ARMS=f24, a FRESH OUTD per cut (box/work/box5_r157/f24_d<d>,
             no joint-cache sharing), output std over the block's own rows (the tool's OFF convention)
  R102       tools/loop/mg_r102_bb.py MODE=rows CUT=C_d REF_MU=0.340814 REF_SD=0.238863 (the MODE=val constants on every block and on val)
Row bookkeeping: box/work/box5_r157/{rows,pos}_v_d<d>.npy (asserted Rtr[pos] == rows, 10-row event runs, e_ts >= cut).
  python box/box5_r157_build.py   -> box/work/box5_r157/mx_e_{tr,va}.npy (165 cols)
"""
import numpy as np

O = "box/work/box5_r157/"; J = "box/work/box5_j40d/"
Rtr = np.load("box/work/k16/v_Rtr.npy").astype(np.int64); Rva = np.load("box/work/k16/v_Rva.npy").astype(np.int64)
X = np.load(J + "mx_d_tr.npy"); XV = np.load(J + "mx_d_va.npy"); assert len(X) == len(Rtr) and len(XV) == len(Rva)
f = np.zeros(len(Rtr), np.float32); r = np.zeros(len(Rtr), np.float32); covered = np.zeros(len(Rtr), bool)
for d in (1, 2, 3):
    pos = np.load(O + f"pos_v_d{d}.npy"); rows = np.load(O + f"rows_v_d{d}.npy"); assert np.array_equal(Rtr[pos], rows)
    f[pos] = np.load(O + f"f24_d{d}/r101_f24_b14_bua0.3_jbua0.15_va.npy"); r[pos] = np.load(O + f"r102_d{d}.npy"); covered[pos] = True
assert covered.all()
fv = np.load(O + "f24_d4/r101_f24_b14_bua0.3_jbua0.15_va.npy").astype(np.float32); rv = np.load(O + "r102_d4.npy").astype(np.float32)
np.save(O + "mx_e_tr.npy", np.hstack([X, f[:, None], r[:, None]]).astype(np.float32)); np.save(O + "mx_e_va.npy", np.hstack([XV, fv[:, None], rv[:, None]]).astype(np.float32))
print("mx_e", X.shape[1] + 2, "cols; tr", len(Rtr), "va", len(Rva))
