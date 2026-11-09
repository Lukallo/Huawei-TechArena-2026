#!/usr/bin/env python3
"""box5 R56 = box/box4_r55_drift.py (box4) with the lineage K and the R25 file tag as env (K=24, WTAG=_r25gb1 by default = box4's exact file names).
box4 R55: ONE drift-column file for R53n v2 and osprey's R54 gate = osprey's box/osprey_gatecols.py columns VERBATIM (same code, cols 0-3:
g_nu, g_drift (1 - cos early/late halves, production sphere-8 at c; 0 when < 6 clicks), g_thin [< 6 clicks], g_ni) + col 4 u_late_cos =
cos(late-half centroid, item) - cos(full centroid, item) in R25 (_r25gb1 at c) space, same deduped (user, item) click log < c (0 when < 2 clicks).
Training block d at c_d = T0 + d days, test rows at C4 / C7; all inputs < c (asserted). Rows = box1's K24 lineage (box/work/k24).
Output box/work/r55/drift_{val,final}.npz: Ftr / Ate float32, names, Rtr / Rte.
  MODE=val|final python box/box4_r55_drift.py
"""
import os

import numpy as np
import pandas as pd

T0, DAY, NU, NI = 1737331200, 86400, 54456, 50000
MODE = os.environ["MODE"]; DIR = os.environ.get("DIR", "box/work/k24"); OUTD = os.environ.get("OUTD", "box/work/r55"); os.makedirs(OUTD, exist_ok=True)
VR25 = os.environ.get("VR25", "box/work/k24r25")
VDIR = os.environ.get("VDIR", "box/work/k24"); KK = int(os.environ.get("K", 24)); WTAG = os.environ.get("WTAG", "_r25gb1")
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
    V = np.load(f"{VDIR}/sphfit_c{c}_k{KK}_lw.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True)
    rank = d.groupby("u").cumcount().values; half = rank >= (nu[d.u.values] / 2)
    A = np.zeros((NU, 8)); B = np.zeros((NU, 8)); np.add.at(A, d.u.values[~half], V[d.i.values[~half]]); np.add.at(B, d.u.values[half], V[d.i.values[half]])
    drift = (A * B).sum(1) / (np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1) + 1e-9); drift = np.where(nu >= 6, drift, 1.0)
    W = np.load(f"{VR25}/sphfit_c{c}_k{KK}{WTAG}.npy").astype(np.float64); W /= np.linalg.norm(W, axis=1, keepdims=True)
    F_ = np.zeros((NU, 8)); L_ = np.zeros((NU, 8)); np.add.at(F_, d.u.values, W[d.i.values]); np.add.at(L_, d.u.values[half], W[d.i.values[half]])
    F_ /= np.linalg.norm(F_, axis=1, keepdims=True) + 1e-12; L_ /= np.linalg.norm(L_, axis=1, keepdims=True) + 1e-12
    lc = ((L_[users] - F_[users]) * W[items]).sum(1); lc[nu[users] < 2] = 0
    assert d.t.max() < c
    return np.c_[np.log1p(nu[users]), 1 - drift[users], (nu[users] < 6).astype(float), np.log1p(ni[items]), lc].astype(np.float32)


Gtr = np.zeros((len(Rtr), 5), np.float32)
for d in range(1, NTR + 1):
    m = blk == d; assert ets[m].min() >= T0 + d * DAY; Gtr[m] = cols_at(T0 + d * DAY, r_user[Rtr[m]], r_item[Rtr[m]])
S_te = T if MODE == "val" else E
assert S_te["e_ts"][S_te["r_ev"][Rte]].min() >= T0 + TEST_DAY * DAY
Gte = cols_at(T0 + TEST_DAY * DAY, S_te["r_user"][Rte].astype(np.int64), S_te["r_item"][Rte].astype(np.int64))
assert np.isfinite(Gtr).all() and np.isfinite(Gte).all()
names = np.array(["g_nu", "g_drift", "g_thin", "g_ni", "u_late_cos"])
np.savez(f"{OUTD}/drift_{MODE}.npz", Ftr=Gtr, Ate=Gte, names=names, Rtr=Rtr, Rte=Rte, mode=MODE)
print(f"R56_OK {MODE}: {OUTD}/drift_{MODE}.npz Ftr {Gtr.shape} Ate {Gte.shape}; train means " + ", ".join(f"{n} {v:.3f}" for n, v in zip(names, Gtr.mean(0)))
      + "; test means " + ", ".join(f"{n} {v:.3f}" for n, v in zip(names, Gte.mean(0))), flush=True)
