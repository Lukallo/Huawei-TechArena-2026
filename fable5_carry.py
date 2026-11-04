"""Fable round 5: user has-click residual carry-over rider (shrinkage fix for the base's over-reaction).

For each target row, the user's event-level residual at their day-4 val event (the first event after 24 Jan):
    r_u = (clicks in that event) - sum_i iso(P5)_i,  iso = isotonic map of probit-rank(P5_va) on y_va (val labels).
Rows whose user has no day-4 val event get 0. On the d6 leg, rows whose d6 event IS the day-4 val event (11 %) get 0
(otherwise the column holds the row's own label). Eval events are all after 27 Jan, so none coincide with a val event.
Use as a rider: probit(rank(base)) + w * z(col), w < 0 (d6 gate w -0.015).

  python fable5_carry.py d6   OUT.npy     # rows in data/r8/d6/box5_d6_rows.npy order
  python fable5_carry.py eval OUT.npy     # rows in pool ev_rowid order
"""
import sys

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.isotonic import IsotonicRegression

mode, out = sys.argv[1], sys.argv[2]
P = np.load("data/r8/pool_r6_rg.npz")
D = np.load("data/train.npz")
r_ev, r_user = D["r_ev"], D["r_user"]
vr, y4 = P["va_rowidx"], P["y_va"]
b4 = np.load("data/r8/box2_PROBE_P5_va.npy").astype(float)
z4 = norm.ppf((rankdata(b4) - 0.5) / len(b4))
p4 = IsotonicRegression(out_of_bounds="clip").fit(z4, y4).predict(z4)
ev4 = r_ev[vr]
ue4, inv = np.unique(ev4, return_inverse=True)
assert (np.bincount(inv) == 10).all()
res = np.bincount(inv, weights=y4 - p4)  # per val event
usr = np.zeros(len(ue4), dtype=np.int64)
usr[inv] = r_user[vr]
nU = int(max(r_user.max(), np.load("data/eval.npz")["r_user"].max())) + 1
R = np.zeros(nU)
E4 = np.full(nU, -1, dtype=np.int64)
R[usr] = res
E4[usr] = ue4

if mode == "d6":
    rows = np.load("data/r8/d6/box5_d6_rows.npy")
    u, ev = r_user[rows], r_ev[rows]
    col = np.where(E4[u] == ev, 0.0, R[u])
    print("d6 rows with own-event overlap zeroed:", round(float((E4[u] == ev).mean()), 4))
else:
    E = np.load("data/eval.npz")
    pos = {r: i for i, r in enumerate(E["r_rowid"])}
    idx = np.array([pos[r] for r in P["ev_rowid"]])
    u = E["r_user"][idx]
    assert E["e_ts"][E["r_ev"][idx]].min() >= 1737331200 + 7 * 86400
    col = R[u]
    print("eval rows whose user has a day-4 val event:", round(float((E4[u] >= 0).mean()), 4))
np.save(out, col.astype(np.float32))
print(f"CARRY_OK {mode} rows {len(col)} sd {col.std():.4f} nonzero {(col != 0).mean():.4f} -> {out}")
