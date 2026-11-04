#!/usr/bin/env python3
"""Zed / Marsellus 19:07 check: does the shipped EVAL exposure matrix (box3's mx_g6_fev.npy = box/work/k24/expo_final.npz Ate + G6 final
columns) follow final_Rev row order? Recompute exposure_feats (r5b_expo.py, base = train rows < C7) for the eval rows taken in
final_Rev order, exactly as box/family.py:51 / :133-135 do, and compare column-wise to the shipped Ate (same names / order).
  python box/box3_expo_ev_check.py
"""
import sys
import numpy as np
sys.path.insert(0, "box"); sys.path.insert(0, ".")
from r5b_expo import exposure_feats, first_event_mask
T = np.load("data/train.npz"); E = np.load("data/eval.npz")
R = np.load("box/work/k24/final_Rev.npy"); z = np.load("box/work/k24/expo_final.npz"); Ate, names = z["Ate"], list(z["names"])
print("final_Rev == arange:", np.array_equal(R, np.arange(len(R))), "| shipped Ate", Ate.shape, flush=True)
C7 = 1737331200 + 7 * 86400; r_ts = T["e_ts"][T["r_ev"]]
te_u, te_i, te_ts = E["r_user"][R], E["r_item"][R], E["e_ts"][E["r_ev"][R]]
F = exposure_feats(T["r_user"][r_ts < C7], T["r_item"][r_ts < C7], te_u, te_i, first_event_mask(te_u, te_ts))
k = sorted(F); assert names[:len(k)] == k, "column names differ"
X = np.column_stack([F[n] for n in k]).astype(np.float32)
d = np.abs(X - Ate[:, :len(k)]).max(0)
print(f"recomputed {len(k)} exposure columns in final_Rev order vs shipped: max |d| per column: max {d.max():.3e}, median {np.median(d):.3e}", flush=True)
# control: same recompute read in eval.npz (arange) order would differ if the order mattered
if not np.array_equal(R, np.arange(len(R))):
    inv = np.argsort(R); d2 = np.abs(X[inv] - Ate[:, :len(k)]).max(0)
    print(f"control (rows permuted to eval.npz order): max |d| median {np.median(d2):.3e} (should be large)", flush=True)
mx = np.load("box/work/box3/mx_g6_fev.npy")
print("mx_g6_fev first block == expo_final Ate:", np.array_equal(mx[:, :Ate.shape[1]], Ate.astype(np.float32)), flush=True)
