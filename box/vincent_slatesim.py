#!/usr/bin/env python3
"""vincent: SLATE SUBSTITUTION column (within-slate, label-free, < cut). For each of 8 independent item embeddings built in
box/vincent_ixfeat.py (BM25-SVD k8/16/24/32/48, item-item PPMI-SVD k8/16/32; SLATE=1 saves vin/V_<src>_<side>.npy):
  sim_i = mean_{j != i in slate} cos(v_i, v_j), within-event demeaned + std, then residualised on the item's hubness
  (cos to the impression-weighted mean item vector < cut, within part) -> slate-relative part only.
Column = within(sum over the 8 embeddings). Expected sign of g: NEGATIVE (items similar to their slate-mates are substitutes).
  python box/vincent_slatesim.py   -> vin/out/vincent_slatesim_{va,ev}.npy"""
import sys; sys.path.insert(0, "box"); import numpy as np
from vincent_gate import within
T = np.load("data/train.npz"); EV = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ts = T["e_ts"][T["r_ev"]]
SRC = ["svd8", "svd16", "svd24", "svd32", "svd48", "ppmi8", "ppmi16", "ppmi32"]
for side, cut, items in (("va", 1737676800, T["r_item"][Z["va_rowidx"]]), ("ev", 1737936000, EV["r_item"])):
    items = items.astype(np.int64); w = np.bincount(T["r_item"][r_ts < cut], minlength=50000).astype(float); acc = 0
    for src in SRC:
        V = np.load(f"vin/V_{src}_{'val' if side == 'va' else 'ev'}.npy").astype(float); k = V.shape[1]
        mu = (V * w[:, None]).sum(0); mu /= np.linalg.norm(mu); h = within(V[items] @ mu)
        Vi = V[items].reshape(-1, 10, k); S = np.einsum("eik,ejk->eij", Vi, Vi); S[:, np.arange(10), np.arange(10)] = np.nan
        s = within(np.nanmean(S, 2).ravel()); acc = acc + within(s - (s @ h) / (h @ h) * h)
    np.save(f"vin/out/vincent_slatesim_{side}.npy", within(acc).astype(np.float32)); print(side, "saved")
