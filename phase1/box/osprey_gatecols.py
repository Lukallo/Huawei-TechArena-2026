#!/usr/bin/env python3
"""osprey R54: per-row gate inputs for the MNL net's per-user temperature, leak-safe per block cutoff.
For every cache row (training block d as of its own cutoff c_d = T0 + d days, test rows as of C4 (val) / C7 (final)):
  g_nu   = log1p(user's distinct clicks before c)            (user evidence)
  g_drift= cos(centroid of the user's earlier-half clicks, centroid of the later-half clicks) before c, in the production sphere-8
           item space at c (box/work/k24/sphfit_c<c>_k24_lw.npy); 1 when the user has < 6 clicks (no drift measurable)
  g_thin = 1 if the user has < 6 clicks (drift unmeasured; box4 R53 2b: t3 -0.197)
  g_ni   = log1p(item's distinct clickers before c)           (item popularity)
g_drift is stored as 1 - cos. Appended (in this order) to an existing MNL exposure-input matrix (BASE_TR/BASE_TE, rows = the cache's {v_|final_}Rtr / Rva|Rev).
  MODE=val|final DIR=<cache dir> BASE=<prefix of mx_* inputs> OUT=<prefix> [VDIR=box/work/k24] python box/osprey_gatecols.py
"""
import os

import numpy as np
import pandas as pd

T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
MODE, DIR, BASE, OUT = os.environ["MODE"], os.environ["DIR"], os.environ["BASE"], os.environ["OUT"]
VDIR = os.environ.get("VDIR", "box/work/k24")
NTR, TEST_DAY = (3, 4) if MODE == "val" else (6, 7)
pre_ = "v_" if MODE == "val" else "final_"
Rtr = np.load(f"{DIR}/{pre_}Rtr.npy").astype(np.int64); Rte = np.load(f"{DIR}/{'v_Rva' if MODE == 'val' else 'final_Rev'}.npy").astype(np.int64)
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
r_ev, r_user, r_item, r_click = T["r_ev"], T["r_user"].astype(np.int64), T["r_item"].astype(np.int64), T["r_click"]
e_user, e_ts = T["e_user"], T["e_ts"]
ets = e_ts[r_ev][Rtr]; blk = np.zeros(len(Rtr), int)
for b, s in enumerate(np.r_[0, np.flatnonzero(np.diff(ets) < 0) + 1]):
    blk[s:] = b + 1
assert np.unique(blk).tolist() == list(range(1, NTR + 1)), "cache blocks"
hu = np.r_[np.repeat(e_user, np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))]
hi = np.r_[T["h_item"], E["h_item"]]; ht = np.r_[T["h_ts"], E["h_ts"]]
ck = r_click == 1
LU = np.r_[hu, r_user[ck]].astype(np.int64); LI = np.r_[hi, r_item[ck]].astype(np.int64); LT = np.r_[ht, e_ts[r_ev[ck]]]


def cols_at(c, users, items):
    m = LT < c
    d = pd.DataFrame({"u": LU[m], "i": LI[m], "t": LT[m]}).drop_duplicates(["u", "i"]).sort_values(["u", "t"])
    nu = np.bincount(d.u.values, minlength=NU).astype(float); ni = np.bincount(d.i.values, minlength=NI).astype(float)
    V = np.load(f"{VDIR}/sphfit_c{c}_k24_lw.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True)
    rank = d.groupby("u").cumcount().values; half = rank >= (nu[d.u.values] / 2)
    A = np.zeros((NU, 8)); B = np.zeros((NU, 8)); np.add.at(A, d.u.values[~half], V[d.i.values[~half]]); np.add.at(B, d.u.values[half], V[d.i.values[half]])
    drift = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-9); drift = np.where(nu >= 6, drift, 1.0)
    return np.c_[np.log1p(nu[users]), 1 - drift[users], (nu[users] < 6).astype(float), np.log1p(ni[items])].astype(np.float32)


Gtr = np.zeros((len(Rtr), 4), np.float32)
for d in range(1, NTR + 1):
    m = blk == d; Gtr[m] = cols_at(T0 + d * DAY, r_user[Rtr[m]], r_item[Rtr[m]])
S_te = T if MODE == "val" else E
Gte = cols_at(T0 + TEST_DAY * DAY, S_te["r_user"][Rte].astype(np.int64), S_te["r_item"][Rte].astype(np.int64))
for side, G, a, b in (("tr", Gtr, "tr" if MODE == "val" else "ftr", None), ("te", Gte, "va" if MODE == "val" else "fev", None)):
    X = np.load(f"{BASE}_{a}.npy"); assert len(X) == len(G), (a, len(X), len(G))
    np.save(f"{OUT}_{a}.npy", np.hstack([X, G]).astype(np.float32))
print(f"OSPREY_GATECOLS_OK {MODE}: +4 gate cols (g_nu, 1-drift, thin<6, g_ni) -> train {Gtr.shape[0]:,}, test {Gte.shape[0]:,}; "
      f"mean g_nu {Gtr[:, 0].mean():.2f}, 1-drift {Gtr[:, 1].mean():.3f}, thin {Gtr[:, 2].mean():.3f}, g_ni {Gtr[:, 3].mean():.2f}")
