# box4 copy of fable2_tbgroup.py @ adarsh-p-p-pushed-that 0e8a664 + a 'd6' mode (cutoff C6, rows = box5_d6_rows); outputs to ../box4_r98/L1
#!/usr/bin/env python3
"""Fable round 2, lead L1: item-group x time-bucket click lift (docs/R5_LOOP/FABLE_ROUND2.md, test 14).

Item groups = argmax of a KL-NMF (G=20) of the user x item impression matrix (label-free: impressions before the
cutoff plus each target user's own slate). Lift = shrunk log CTR of (group, time_bucket) over the group CTR, from
labels strictly before the cutoff. One float column per target row, used as an additive logit offset.

  python fable2_tbgroup.py val    # VAL_DAY=4 cutoff, rows = pool va_rowidx order -> data/fable2_g20tb_va.npy
  python fable2_tbgroup.py eval   # final cutoff, rows = data/eval.npz order       -> data/fable2_g20tb_ev.npy
Peak RAM about 2.5 GB, about 4 min each.
"""
import sys
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import NMF

NU, NI, G, K = 54456, 50000, 20, 300
mode = sys.argv[1]
T = np.load("data/train.npz")
ets, ev, it, us, yy = T["e_ts"], T["r_ev"], T["r_item"], T["r_user"], T["r_click"].astype(float)
rts = ets[ev]; tb = T["e_tb"][ev]
if mode == "val":
    CUT = 1737676800
    import zipfile, io
    ridx = np.load(sys.argv[2] if len(sys.argv) > 2 else "pool_r6_rg.npz")["va_rowidx"]
    tu, ti, ttb = us[ridx], it[ridx], T["e_tb"][ev[ridx]]
    out = "../box4_r98/L1/fable2_g20tb_va.npy"
elif mode == "d6":   # box4 (JOB-adarsh-r8-2): the VAL_DAY=6 cutoff on box5_d6_rows (train.npz row indices), same construction
    CUT = 1737849600
    ridx = np.load(sys.argv[2])
    tu, ti, ttb = us[ridx], it[ridx], T["e_tb"][ev[ridx]]
    assert (rts[ridx] >= CUT).all(), "d6 target rows must be at/after C6"
    out = "../box4_r98/L1/fable2_g20tb_d6.npy"
else:
    CUT = 1737936000
    E = np.load("data/eval.npz")
    tu, ti, ttb = E["r_user"], E["r_item"], E["e_tb"][E["r_ev"]]
    out = "../box4_r98/L1/fable2_g20tb_ev.npy"
pre = rts < CUT
M = sp.csr_matrix((np.ones(pre.sum() + len(ti), np.float32), (np.r_[us[pre], tu], np.r_[it[pre], ti])), shape=(NU, NI))
H = NMF(G, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=150, random_state=0).fit(M).components_
g = (H / H.sum(1, keepdims=True)).argmax(0)
gi = g[it[pre]]; key = gi * 4 + tb[pre]
c = np.bincount(key, weights=yy[pre], minlength=G * 4); n = np.bincount(key, minlength=G * 4)
pg = np.repeat(np.bincount(gi, weights=yy[pre], minlength=G) / np.bincount(gi, minlength=G), 4)
lift = np.log((c + K * pg) / (n + K)) - np.log(pg)
np.save(out, lift[g[ti] * 4 + ttb].astype(np.float32))
print(out, "group sizes", np.sort(np.bincount(g, minlength=G))[[0, -1]], "lift sd", lift.std().round(4))
