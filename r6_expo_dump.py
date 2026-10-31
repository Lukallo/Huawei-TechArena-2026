#!/usr/bin/env python3
"""Round-6: the Q11 exposure features (r5b_expo.py, same code as r5b_expo_dump.py) for another cache's training rows.
  python r6_expo_dump.py OUT_NAME RTR_PATH     # -> data/OUT_NAME.npy (float16, r5b_expo_cols.txt column order)
Leak rules as r5b_expo_dump.py: base impressions strictly before each row's cutoff, plus the row's own slate.
"""
import sys

import numpy as np

from r5b_expo import exposure_feats, first_event_mask

DAY, T0 = 86400, 1737331200
T = dict(np.load("data/train.npz")); r_ts = T["e_ts"][T["r_ev"]]
names = open("data/r5b_expo_cols.txt").read().split()
out_name, R = sys.argv[1], np.load(sys.argv[2])
ets = r_ts[R]; blk = np.zeros(len(R), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
    blk[s:] = b + 1
assert (ets >= T0 + blk * DAY).all(), "a training row lies before its block's cutoff"
out = np.zeros((len(R), len(names)), np.float16)
for d in np.unique(blk):
    m = blk == d; rr = R[m]; c = T0 + d * DAY
    mb = r_ts < c
    F = exposure_feats(T["r_user"][mb], T["r_item"][mb], T["r_user"][rr], T["r_item"][rr],
                       first_event_mask(T["r_user"][rr], r_ts[rr]))
    assert sorted(F) == names
    out[m] = np.column_stack([F[k] for k in names]).astype(np.float16); del F
    print(f"cutoff day {d}: {m.sum():,} rows", flush=True)
np.save(f"data/{out_name}.npy", out); print(f"wrote data/{out_name}.npy {out.shape}")
