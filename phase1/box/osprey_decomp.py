#!/usr/bin/env python3
"""osprey R2: split global val AUC into WITHIN-event pairs and BETWEEN-event pairs, plus event-level has-click AUC of the score's
event mass, for combo10 and our calibrated single models. If a calibrated single wins the BETWEEN part, a hybrid (combo10's
within-event order x the single's event-level click mass) is a cheap structural test of what top teams' calibrated models do.
  python box/osprey_decomp.py
"""
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

Z = np.load("adx/pool_rg/pool_r6_rg.npz"); y = Z["y_va"].astype(int); vri = Z["va_rowidx"]
T = np.load("data/train.npz"); ev = T["r_ev"][vri]; assert (ev.reshape(-1, 10) == ev.reshape(-1, 10)[:, :1]).all()


def align(v, r):
    return pd.Series(np.asarray(v, np.float64).ravel(), index=np.asarray(r)).reindex(vri).values


def decomp(s):
    s = np.asarray(s, np.float64); n1 = y.sum(); n0 = len(y) - n1
    g = roc_auc_score(y, s)
    S = s.reshape(-1, 10); Y = y.reshape(-1, 10); within_c = 0.0; within_p = 0
    for k in range(10):                                       # concordant within-event (pos, neg) pairs, ties = 1/2
        pos = Y[:, k] == 1
        if not pos.any(): continue
        ps = S[pos, k][:, None]; neg = (Y[pos] == 0)
        within_c += ((S[pos] < ps) & neg).sum() + 0.5 * ((S[pos] == ps) & neg).sum(); within_p += neg.sum()
    tot_p = n1 * n0; tot_c = g * tot_p
    w = within_c / within_p; b = (tot_c - within_c) / (tot_p - within_p)
    mass = S.sum(1) if (S > 0).all() else np.exp(S).sum(1)
    e_auc = roc_auc_score(Y.sum(1) > 0, mass)
    return g, w, b, within_p / tot_p, e_auc


C = {"combo10 (rank blend)": np.load("../box6_dl/c10/x/combo10_va.npy")}
k20 = np.load("box/work/k20/v_Rva.npy"); k24 = np.load("box/work/k24/v_Rva.npy")
for s in (0, 1):
    C[f"J26 K20 a seed{s} (MNL probs)"] = align(np.load(f"box/work/k20/v_box6_j26k20a_va_seed{s}.npy"), k20)
W = "../box6_jobs/j18k24/box/work/l15/"
C["J39 m (MNL head probs)"] = align(np.load(W + "osp_j18g6mm_va.npy"), np.load(W + "osp_j18g6m_Rva.npy"))
C["J39 x (LightGBM probs)"] = align(np.load(W + "osp_j18g6mx_va.npy"), np.load(W + "osp_j18g6m_Rva.npy"))
print(f"{'model':30s} {'global':>8s} {'within':>8s} {'between':>8s} {'w-share':>8s} {'event AUC':>9s}")
for k, v in C.items():
    assert not np.isnan(v).any(), k
    g, w, b, sh, e = decomp(v)
    print(f"{k:30s} {g:8.5f} {w:8.5f} {b:8.5f} {sh:8.4f} {e:9.5f}", flush=True)

# hybrid: combo10's within-event shares x a calibrated single's event click mass
c10 = rankdata(C["combo10 (rank blend)"]) / len(y)
j = C["J26 K20 a seed0 (MNL probs)"]; Jm = j.reshape(-1, 10); mass = Jm.sum(1, keepdims=True)
for temp in (2.0, 5.0, 10.0, 20.0):
    sc = np.exp(temp * c10.reshape(-1, 10)); share = sc / sc.sum(1, keepdims=True)
    h = (share * mass).ravel(); g, w, b, sh, e = decomp(h)
    print(f"hybrid T{temp:<4g} combo10 share x J26 mass   {g:8.5f} {w:8.5f} {b:8.5f} {sh:8.4f} {e:9.5f}")
