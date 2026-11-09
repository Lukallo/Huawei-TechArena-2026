#!/usr/bin/env python3
"""Does longer fine-tuning of the item vectors help? (issue #23, docs/PROBE_TRANSFORMER.md section 19)

The pipeline fine-tunes item vectors for FT_EPOCHS = 8 (softmax_ft.finetune), a value never tested. Another team's
public package uses 8-dim sphere vectors trained for 64 and 128 epochs. Refit the VAL_DAY=4 vectors (same SVD start
as build_ft.py, clicked events before day 4) for several epoch counts, project to the 8-sphere as the pipeline does,
and score the taste term alone (skip-aware Rocchio user, within-event AUC on the clicked VAL_DAY=4 events) plus its
median cosine to the 8-epoch sphere. Vectors are saved as data/ft_c{c}_k14_r0.4_c0.35_e{E}.npz, so a pipeline run
with FT_EPOCHS=E picks them up.

  python ft_epochs_test.py 8 24 64
"""
import os
import sys

import numpy as np

epochs = [int(a) for a in sys.argv[1:]] or [8, 24, 64]
sys.argv = sys.argv[:1]
os.environ.setdefault("K_SVD", "14")
import scipy.sparse as sp  # noqa: E402
from scipy.sparse.linalg import svds  # noqa: E402

import pipeline as P  # noqa: E402
from softmax_ft import finetune  # noqa: E402

F32 = np.float32
c = int(P.T0 + 4 * P.DAY)
unit = lambda X: X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
NU, NI, T = P.NU, P.NI, P.T
k = np.searchsorted(P.L_ts, c); lu, li = P.L_u[:k].astype(np.int64), P.L_i[:k].astype(np.int64)
lk, lc, _ = P.count_keys(lu * NI + li)
X = sp.csr_matrix((np.ones(len(lk), F32) + np.log(lc), (lk // NI, lk % NI)), shape=(NU, NI))
rn = np.asarray(X.sum(1)).ravel(); X = sp.diags(1 / np.power(np.maximum(rn, 1), 0.4)) @ X
cn = np.asarray(X.sum(0)).ravel(); X = X @ sp.diags(1 / np.power(np.maximum(cn, 1), 0.35))
_, s_, Vt_ = svds(X.astype(np.float64), k=14, random_state=0)
Vn = unit((Vt_.T * np.sqrt(s_)).astype(F32))
o = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
items_by_ev = T["r_item"][o].reshape(-1, 10); y_by_ev = T["r_click"][o].reshape(-1, 10)
tr = np.where((T["e_ts"] < c) & (y_by_ev.max(1) == 1))[0]
H, _, _ = P.padded_hist(T, tr)

m = (T["e_ts"][T["r_ev"]] < c) & (T["r_click"] == 0); su, si = T["r_user"][m], T["r_item"][m]
nc = np.bincount(lu, minlength=NU)[:, None]; ns = np.bincount(su, minlength=NU)[:, None]
R = np.load("data/ovn_Rva.npy"); ru, ri = T["r_user"][R], T["r_item"][R]
Y = np.load("data/ovn_yva.npy").reshape(-1, 10); has = Y.max(1) == 1


def sphere(Vf):
    Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:8]
    return unit(Vc @ W.T).astype(F32)


def within(V):
    Qa = np.zeros((NU, 8), F32); np.add.at(Qa, lu, V[li]); Qa /= np.maximum(nc, 1)
    Qb = np.zeros((NU, 8), F32); np.add.at(Qb, su, V[si]); Qb /= np.maximum(ns, 1)
    U = unit(Qa - 0.8 * (ns / (ns + 50)) * Qb)
    S = np.einsum("ij,ij->i", U[ru], V[ri]).reshape(-1, 10)[has]; Yc = Y[has]; sc = (S * Yc).sum(1)[:, None]
    return float(((sc > S) + 0.5 * (sc == S)).sum(1).mean() / 9 - 1 / 18)


ref = None
for E in epochs:
    path = f"data/ft_c{c}_k14_r0.4_c0.35_e{E}.npz"
    if os.path.exists(path):
        V = np.load(path)["V"]
    else:
        V, b = finetune(Vn, items_by_ev[tr], y_by_ev[tr].argmax(1), H, epochs=E, log=lambda *a: None)
        np.savez(path, V=V, b=b)
    S8 = sphere(V)
    if ref is None:
        ref = S8
    Uo, _, Wo = np.linalg.svd(S8.T @ ref); al = S8 @ (Uo @ Wo)
    P.log(f"FT epochs {E:3d}: taste-term within-event AUC {within(S8):.4f}   "
          f"median cosine to the {epochs[0]}-epoch sphere {np.median(np.einsum('ij,ij->i', al, ref)):.3f}")
