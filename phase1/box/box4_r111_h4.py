#!/usr/bin/env python3
"""box4 R111 H4 (Marsellus 23:22): is the empty-history no-click gap (has-click real 0.429 vs twin 0.548, magpie R1) an outside-option
constant the twin lacks? Same estimator on every dataset (so the real-vs-twin comparison is like for like):
  users  = Rocchio mean of the user's clicks < C4 (logged clicks of events < C4 + history clicks < C4, deduped), unit; zero if none
  items  = the dataset's own K14 lsphfit at C4 (unit rows)
  MNL    z_k = beta u.v_k + gamma rep_k (10 shown), z_0 = c_E if the event's own history is empty else c_N; ML on events < C4
Reported per dataset: has-click rate of empty / non-empty events, fitted (beta, gamma, c_E, c_N), and c_E - c_N.
  DATA=<dir with train.npz> VF=<sphfit .npy> python box/box4_r111_h4.py   (run from ../box4_r23)
"""
import os

import numpy as np
from scipy.optimize import minimize

C4, NI = 1737676800, 50000
D = os.environ["DATA"]; T = np.load(f"{D}/train.npz")
o = np.argsort(T["r_ev"], kind="stable"); C = T["r_item"][o].reshape(-1, 10).astype(np.int64); Y = T["r_click"][o].reshape(-1, 10).astype(bool)
eu, ets = T["e_user"].astype(np.int64), T["e_ts"]; hl = np.diff(T["h_off"]); NU = int(eu.max()) + 1
V = np.load(os.environ["VF"]).astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
pre = np.flatnonzero(ets < C4); Cp, Yp, Up = C[pre], Y[pre], eu[pre]; emp = hl[pre] == 0
hu = np.repeat(eu, hl); hm = T["h_ts"] < C4
key = np.unique(np.r_[np.repeat(Up, 10)[Yp.ravel()] * NI + Cp[Yp], hu[hm] * NI + T["h_item"][hm].astype(np.int64)])
U = np.zeros((NU, V.shape[1])); np.add.at(U, key // NI, V[key % NI]); nrm = np.linalg.norm(U, axis=1); U = U / np.maximum(nrm, 1e-12)[:, None]
hev = np.repeat(np.arange(len(ets)), hl); hk = np.unique(hev.astype(np.int64) * NI + T["h_item"])
R = np.isin(pre[:, None].astype(np.int64) * NI + Cp, hk).astype(float)
F = np.einsum("nd,nkd->nk", U[Up], V[Cp]); yo = (~Yp.any(1)).astype(float)


def nll(th):
    z = th[0] * F + th[1] * R; z0 = np.where(emp, th[2], th[3]); m = np.maximum(z.max(1), z0)
    return -((z * Yp).sum(1) + z0 * yo - (m + np.log(np.exp(z - m[:, None]).sum(1) + np.exp(z0 - m)))).mean()


th = minimize(nll, np.array([5.0, 0.3, 1.0, 1.0]), method="L-BFGS-B").x
th1 = minimize(lambda t: nll(np.r_[t[0], t[1], t[2], t[2]]), np.array([5.0, 0.3, 1.0]), method="L-BFGS-B").x
print(f"{D}: events < C4 {len(pre):,}, empty-history {emp.mean():.4f} | has-click empty {(1 - yo[emp]).mean():.4f} non-empty {(1 - yo[~emp]).mean():.4f} | "
      f"empty users with no Rocchio u {(nrm[Up[emp]] < 1e-9).mean():.3f}")
print(f"  fit: beta {th[0]:.3f} gamma {th[1]:.3f} c_E {th[2]:.3f} c_N {th[3]:.3f} -> c_E - c_N {th[2] - th[3]:+.3f}; "
      f"NLL gain of the split over one c: {nll(np.r_[th1[0], th1[1], th1[2], th1[2]]) - nll(th):+.6f} per event")
