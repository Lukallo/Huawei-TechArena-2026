#!/usr/bin/env python3
"""Where does our estimator lose against the twin's truth? (docs/PROBE_TRANSFORMER.md section 8)

On the twin's VAL_DAY=4 split, within-event AUC of the taste term u.v_j with the true or estimated user and item vectors:
  true U + true V        ceiling of the taste term
  true U + estimated V   loss from items only
  est. U + true V        loss from users only (users estimated from the twin's clicks and skips with true items)
  est. U + estimated V   both, as our pipeline's taste features see them
Estimated V = the pipeline's own fine-tuned vectors at the day-4 cutoff, projected to 8 dims as the pipeline does, then
rotated onto the truth (orthogonal Procrustes; a rotation does not change any within-event ranking). Estimated U =
mean of clicked minus shrunk mean of skipped item vectors (Rocchio, as twin.py), from clicks before the cutoff.

  python twin_swap.py data/twin_b4.7
"""
import sys

import numpy as np

F32 = np.float32
DAY, T0 = 86400, 1737331200
c = T0 + 4 * DAY
D = sys.argv[1]
T = dict(np.load(f"{D}/train.npz")); tr = np.load(f"{D}/truth.npz"); Ut, Vt = tr["U"], tr["V"]
NU, NI = Ut.shape[0], Vt.shape[0]
Vf = np.load(f"{D}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]
Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:8]
Ve = Vc @ W.T; Ve = (Ve / np.linalg.norm(Ve, axis=1, keepdims=True)).astype(F32)
Uo, _, Wo = np.linalg.svd(Ve.T @ Vt); Ve = (Ve @ (Uo @ Wo)).astype(F32)
cosv = np.einsum("ij,ij->i", Ve, Vt)

# click and skip log strictly before the cutoff (histories carry warm-up clicks; train rows carry skips)
hu = T["e_user"][np.repeat(np.arange(len(T["e_ts"])), np.diff(T["h_off"]))]
key = np.unique((hu.astype(np.int64) * NI + T["h_item"]) * 2**21 + (T["h_ts"] - T["h_ts"].min()) // 60)
lu = ((key // 2**21) // NI).astype(int); li = ((key // 2**21) % NI).astype(int); lt = (key % 2**21) * 60 + T["h_ts"].min()
k = lt < c; lu, li = lu[k], li[k]
r_ts = T["e_ts"][T["r_ev"]]
ms = (r_ts < c) & (T["r_click"] == 0); su, si = T["r_user"][ms], T["r_item"][ms]
nc = np.bincount(lu, minlength=NU)[:, None]; ns = np.bincount(su, minlength=NU)[:, None]
icl = np.bincount(li, minlength=NI)


def rocchio(V):
    Qa = np.zeros((NU, 8), F32); np.add.at(Qa, lu, V[li]); Qa /= np.maximum(nc, 1)
    Qb = np.zeros((NU, 8), F32); np.add.at(Qb, su, V[si]); Qb /= np.maximum(ns, 1)
    return Qa - 0.8 * (ns / (ns + 50)) * Qb


mv = np.where((T["e_ts"] >= c) & (T["e_ts"] < T0 + 7 * DAY))[0]
_, f = np.unique(T["e_user"][mv], return_index=True); evs = mv[f]
o = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)[evs]
C = T["r_item"][o]; Y = T["r_click"][o]; has = Y.max(1) == 1; ue = T["e_user"][evs]


def within(U, V):
    S = np.einsum("ed,ekd->ek", U[ue], V[C])[has]; sc = S[Y[has] == 1][:, None]
    return float(((sc > S) + 0.5 * (sc == S)).sum(1).mean() / 9 - 1 / 18)


Ue_t = rocchio(Vt); Ue_e = rocchio(Ve)
cu = np.einsum("ij,ij->i", Ue_t / (np.linalg.norm(Ue_t, axis=1, keepdims=True) + 1e-9), Ut)
print(f"{D}: item cos to truth median {np.median(cosv):.3f} (items with <15 clicks {np.median(cosv[icl < 15]):.3f}, "
      f">=40 clicks {np.median(cosv[icl >= 40]):.3f}); user cos (Rocchio, true items) median {np.median(cu[nc[:, 0] > 0]):.3f}")
print(f"  within-event AUC of the taste term on {has.sum():,} clicked val events:")
print(f"    true U + true V      {within(Ut, Vt):.4f}")
print(f"    true U + est. V      {within(Ut, Ve):.4f}")
print(f"    est. U + true V      {within(Ue_t, Vt):.4f}")
print(f"    est. U + est. V      {within(Ue_e, Ve):.4f}")
