"""Fable round 4: slate-crowding rider (nested-logit / posterior-predictive context effect).

For each row: the candidate's taste-space similarity to its 9 slate competitors, each competitor weighted by its
within-slate softmax share under the base score, minus the slate mean of that quantity:
    nl_i = sum_{j != i} cos(v_i, v_j) * w_j / sum_{j != i} w_j,   w_j = exp(B * z(base)_j),   col = nl_i - mean_slate(nl)
Item vectors: the leak-fixed sphere fit at the cutoff (data/sphfit_c{cutoff}_k24_lw.npy). Label-free apart from the
base score itself; the slate is the row's own slate. Use as a rider: probit(rank(base)) + w * z(col), w < 0
(gate: day 4 w -0.025..-0.04, day 6 w -0.015..-0.02).

  python fable4_crowd.py val  BASE_VA.npy  OUT.npy  [B]   # base in pool va_rowidx order (VAL_DAY=4, cutoff 24 Jan)
  python fable4_crowd.py d6   BASE_D6.npy  OUT.npy  [B]   # base in data/r8/d6/box5_d6_rows.npy order (cutoff 26 Jan)
  python fable4_crowd.py eval BASE_EV.npy  OUT.npy  [B]   # base in pool ev_rowid order (cutoff 27 Jan)
  POOL=path/to/pool_r6_rg.npz (default data/r8/pool_r6_rg.npz); B default 1.0
"""
import os
import sys

import numpy as np
from scipy.stats import norm, rankdata

T0, DAY = 1737331200, 86400
mode, base_path, out_path = sys.argv[1:4]
B = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
POOL = os.environ.get("POOL", "data/r8/pool_r6_rg.npz")
base = np.load(base_path).astype(np.float64)

if mode == "eval":
    D = np.load("data/eval.npz")
    P = np.load(POOL)
    pos = {r: i for i, r in enumerate(D["r_rowid"])}
    rows = np.array([pos[r] for r in P["ev_rowid"]])
    cut = T0 + 7 * DAY
else:
    D = np.load("data/train.npz")
    if mode == "val":
        rows = np.load(POOL)["va_rowidx"]
        cut = T0 + 4 * DAY
    else:
        rows = np.load("data/r8/d6/box5_d6_rows.npy")
        cut = T0 + 6 * DAY
    assert D["e_ts"][D["r_ev"][rows]].min() >= cut  # targets are after the cutoff, vectors are fitted before it
assert len(base) == len(rows), (len(base), len(rows))

V = np.load(f"data/sphfit_c{cut}_k24_lw.npy")
V = V / np.linalg.norm(V, axis=1, keepdims=True)
_, evk = np.unique(D["r_ev"][rows], return_inverse=True)
assert (np.bincount(evk) == 10).all(), "every slate must be complete (10 rows)"
o = np.lexsort((np.arange(len(rows)), evk))
S = V[D["r_item"][rows][o]].reshape(-1, 10, V.shape[1])
G = np.einsum("eik,ejk->eij", S, S)
zb = norm.ppf(rankdata(base) / (len(base) + 1))[o].reshape(-1, 10)
w = np.exp(B * (zb - zb.max(1, keepdims=True)))
Wm = np.where(np.eye(10, dtype=bool), 0.0, w[:, None, :])
nl = (G * Wm).sum(2) / Wm.sum(2)
nl -= nl.mean(1, keepdims=True)
col = np.empty(len(rows))
col[o] = nl.ravel()
assert np.isfinite(col).all()
np.save(out_path, col.astype(np.float32))
print(f"CROWD_OK {mode} cut {cut} rows {len(col)} sd {col.std():.4f} -> {out_path}")
