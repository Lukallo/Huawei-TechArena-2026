#!/usr/bin/env python3
"""Write the Q11 exposure features (r5b_expo.py) for the cache rows, float16, columns in sorted-name order:
  data/r5b_expo_{spec_tr,spec_va,final_tr,final_ev}.npy  (+ data/r5b_expo_cols.txt)
Same leak rules as r5b_q11_family.py: base impressions strictly before each row's cutoff, plus the row's own slate.
Used by r5b_slatenet_expo.py (the MNL family with a share-only exposure branch).
"""
import numpy as np

from r5b_expo import exposure_feats, first_event_mask

DAY, T0 = 86400, 1737331200
T = dict(np.load("data/train.npz")); E = dict(np.load("data/eval.npz")); r_ts = T["e_ts"][T["r_ev"]]


def feats(c, u, i, ts):
    m = r_ts < c
    return exposure_feats(T["r_user"][m], T["r_item"][m], u, i, first_event_mask(u, ts))


def blocks(R):
    ets = r_ts[R]; blk = np.zeros(len(R), int)
    for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
        blk[s:] = b + 1
    assert (ets >= T0 + blk * DAY).all()
    return blk


names = None
for tag, R, D, c in (("spec_va", np.load("data/spec/pt2tsn24_Rva.npy"), T, T0 + 4 * DAY),
                     ("final_ev", np.load("data/final_Rev.npy"), E, T0 + 7 * DAY)):
    ts = D["e_ts"][D["r_ev"][R]]
    F = feats(c, D["r_user"][R], D["r_item"][R], ts); names = sorted(F)
    np.save(f"data/r5b_expo_{tag}.npy", np.column_stack([F[k] for k in names]).astype(np.float16)); print(tag, flush=True)
for tag, R in (("spec_tr", np.load("data/spec/pt2tsn24_Rtr.npy")), ("final_tr", np.load("data/final_Rtr.npy"))):
    blk = blocks(R); out = np.zeros((len(R), len(names)), np.float16)
    for d in np.unique(blk):
        m = blk == d; rr = R[m]
        F = feats(T0 + d * DAY, T["r_user"][rr], T["r_item"][rr], r_ts[rr])
        out[m] = np.column_stack([F[k] for k in names]).astype(np.float16); del F
    np.save(f"data/r5b_expo_{tag}.npy", out); print(tag, flush=True); del out
open("data/r5b_expo_cols.txt", "w").write("\n".join(names))
