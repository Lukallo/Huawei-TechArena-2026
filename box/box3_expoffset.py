#!/usr/bin/env python3
"""box3 pre-test H-EO: fit the L1 signed-ALS taste vectors with the exposure (typicality) term as a fixed OFFSET.

Mechanism: clicks = taste (u.v) + an independent user x group affinity (exposure channel, R^2 exposure->taste -0.14). Every
taste fit we have (production FT, L1) learns u.v alone, so the typicality share of clicks is absorbed by the taste vectors as
noise; the head only adds exposure back afterwards. Partialling it out of the fit should give cleaner taste vectors.

ex_cos as r5b_expo.py (rank-24 SVD of row/col^0.5-normalised pre-C4 impressions, factor 0 dropped; user profile = mean item
factor over pre-C4 impressions [+ own slate for val rows]). Offset o = standardised, W-centred ex_cos on every observed cell.
L1 = magpie's mg_l1_sals.py fit() (origin/loop-magpie, unmodified except target T -> T - OFFC * o).
  OFFC=<c|auto|auto2|half> python box/box3_expoffset.py      -> box/work/box3/eo_<OFFC>.npz + log lines
"""
import os
import subprocess
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from sklearn.metrics import roc_auc_score

for k, v in dict(K="16", A="0.3", LAM="3", WS="0.1", SW="20", INIT="svd", POOL="adx/pool_rg/pool_r6_rg.npz").items():
    os.environ.setdefault(k, v)
OFFC = os.environ.get("OFFC", "0")
t0 = time.time(); C4 = 1737676800; NU, NI = 54456, 50000
T = np.load("data/train.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ev, r_user, r_item = T["r_ev"], T["r_user"], T["r_item"]; e_ts = T["e_ts"]
y = Z["y_va"].astype(int); vri = Z["va_rowidx"]

# ---- exposure basis at C4 (label-free)
pre = e_ts[r_ev] < C4
bu, bi = r_user[pre].astype(np.int64), r_item[pre].astype(np.int64)
vu, vi = r_user[vri].astype(np.int64), r_item[vri].astype(np.int64)
key = np.unique(np.r_[bu * NI + bi, vu * NI + vi]); Lu, Li = key // NI, key % NI
M = sp.csr_matrix((np.ones(len(Lu), np.float32), (Lu, Li)), shape=(NU, NI))
r = np.asarray(M.sum(1)).ravel(); cc = np.asarray(M.sum(0)).ravel()
Mn = sp.diags(1 / np.maximum(r, 1) ** 0.5) @ M @ sp.diags(1 / np.maximum(cc, 1) ** 0.5)
_, s, Vt = svds(Mn.astype(np.float64), k=24, random_state=0); o = np.argsort(-s)
Fi = Vt[o].T * np.sqrt(s[o]); Fi = (Fi / (np.linalg.norm(Fi, axis=1, keepdims=True) + 1e-9))[:, 1:]
nb = np.bincount(bu, minlength=NU).astype(np.float64)
Pb = np.zeros((NU, 23)); np.add.at(Pb, bu, Fi[bi])
Eu = Pb / np.maximum(nb, 1)[:, None]; Eun = Eu / (np.linalg.norm(Eu, axis=1, keepdims=True) + 1e-9)
own = Fi[vi].reshape(-1, 10, 23).sum(1)
eu_v = (Pb[vu] + np.repeat(own, 10, 0)) / (nb[vu] + 10)[:, None]
ex_v = (eu_v * Fi[vi]).sum(1) / (np.linalg.norm(eu_v, axis=1) + 1e-9)
print(f"exposure basis [{time.time()-t0:.0f}s]  val ex_cos AUC {roc_auc_score(y, ex_v):.5f}", flush=True)


def excos(U, I):
    return (Eun[U] * Fi[I]).sum(1)


# ---- L1 fit with offset hook
src = subprocess.run(["git", "show", os.environ.get("MG_SALS_REF", "089c3b0") + ":mg_l1_sals.py"], capture_output=True, text=True, check=True).stdout
hook = "    T = np.concatenate([np.ones(len(pos)), -A * np.ones(len(skp))])\n"
assert hook in src
src = src.replace(hook, hook + "    T = OFFSET_HOOK(U, I, T, np.concatenate([np.ones(len(pos)), WS * np.ones(len(skp))]))\n")
STAT = {}


def offset_hook(U, I, Tt, Wt):
    oc = excos(U, I); mu = np.average(oc, weights=Wt); sd = np.sqrt(np.average((oc - mu) ** 2, weights=Wt))
    oc = (oc - mu) / sd; cstar = np.sum(Wt * Tt * oc) / np.sum(Wt * oc * oc)
    c = dict(auto=cstar, half=cstar / 2, auto2=2 * cstar).get(OFFC, None)
    c = float(OFFC) if c is None else c
    STAT.update(mu=mu, sd=sd, cstar=cstar, c=c)
    print(f"offset: c* {cstar:.4f}, using c {c:.4f}  (cells {len(U)})", flush=True)
    return Tt - c * oc


g = {"__name__": "mg_l1", "OFFSET_HOOK": offset_hook}; exec(src.split("def event_features")[0], g)
F = g["fit"](C4)
P, Q = F["P"].astype(np.float64), F["Q"].astype(np.float64)
p, q = P[vu], Q[vi]
dot = (p * q).sum(1); cos = dot / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1) + 1e-9)
exs = (ex_v - STAT["mu"]) / STAT["sd"]
ev = r_ev[vri]


def wauc(s_):
    S = s_.reshape(-1, 10); Y = y.reshape(-1, 10); h = Y.sum(1) == 1; S, Y = S[h], Y[h]; ps = (S * Y).sum(1, keepdims=True)
    return float(((S < ps).sum(1) + 0.5 * ((S == ps).sum(1) - 1)).mean() / 9)


line = [f"OFFC {OFFC} c {STAT['c']:.4f}", f"cos AUC {roc_auc_score(y, cos):.5f} within {wauc(cos):.4f}",
        f"dot within {wauc(dot):.4f}"]
for w in (0.05, 0.1, 0.2, 0.3):
    line.append(f"cos+{w}ex within {wauc(cos + w * exs):.4f} AUC {roc_auc_score(y, cos + w * exs):.5f}")
print(" | ".join(line), flush=True)
np.savez("box/work/box3/eo_" + OFFC + ".npz", cos=cos.astype(np.float32), dot=dot.astype(np.float32), ex=exs.astype(np.float32))
print(f"done [{time.time()-t0:.0f}s]")
