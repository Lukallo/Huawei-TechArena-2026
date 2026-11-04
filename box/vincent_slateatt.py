#!/usr/bin/env python3
"""vincent: ATTRACTION-WEIGHTED SLATE SUBSTITUTION. For each of 8 embeddings (vin/V_<src>_<side>.npy, box/vincent_ixfeat.py SLATE=1):
  s_i = sum_{j != i} cos(v_i, v_j) * q_j,  q = softmax over the other 9 candidates of an out-of-sample member score (probit-rank),
  within-slate part, residualised on hubness (within part of cos to the impression-weighted mean vector < cut).
Two attractiveness members from the r6 rg pool (trained < cut, so out-of-sample on val): rglgb and mnlx_lsf_k24_seed0.
Column slateatt = within(within(sum_8 s | rglgb) + within(sum_8 s | mnlx)). Expected g < 0.
  python box/vincent_slateatt.py -> vin/out/vincent_slateatt_{va,ev}.npy (va pool va_rowidx order, ev eval.npz row order)"""
import os, sys; sys.path.insert(0, "box"); import numpy as np
LF = os.environ.get("LF")   # LF=1: label-free attraction z(t_svd24) + 0.3 z(pop) from vin/feat_{va,ev}.npz -> vincent_slateattlf_*
from scipy.special import ndtri
from scipy.stats import rankdata
from vincent_gate import within
T = np.load("data/train.npz"); EV = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz"); r_ts = T["e_ts"][T["r_ev"]]
pr = lambda x: ndtri(rankdata(x) / (len(x) + 1))
SRC = ["svd8", "svd16", "svd24", "svd32", "svd48", "ppmi8", "ppmi16", "ppmi32"]
pos = {r: i for i, r in enumerate(Z["ev_rowid"])}; evmap = np.array([pos[r] for r in EV["r_rowid"]])
for side, cut, items, A in (("va", 1737676800, T["r_item"][Z["va_rowidx"]], {m: Z[f"va_{m}"] for m in ("rglgb", "mnlx_lsf_k24_seed0")}),
                            ("ev", 1737936000, EV["r_item"], {m: Z[f"ev_{m}"][evmap] for m in ("rglgb", "mnlx_lsf_k24_seed0")})):
    items = items.astype(np.int64); w = np.bincount(T["r_item"][r_ts < cut], minlength=50000).astype(float)
    if LF:
        Fs = dict(np.load(f"vin/feat_{side}.npz")); zz = lambda k: (Fs[k].astype(float) - Fs[k].mean()) / Fs[k].std()
        A = {"lf": zz("t_svd24") + 0.3 * zz("pop")}
    acc = {m: 0 for m in A}
    Q = {}
    for m, a in A.items():
        q = np.exp((a if LF else pr(a.astype(float))).reshape(-1, 10)); q = q[:, None, :] * (1 - np.eye(10))[None]; Q[m] = q / q.sum(2, keepdims=True)
    for src in SRC:
        V = np.load(f"vin/V_{src}_{'val' if side == 'va' else 'ev'}.npy").astype(float); k = V.shape[1]
        mu = (V * w[:, None]).sum(0); mu /= np.linalg.norm(mu); h = within(V[items] @ mu)
        Vi = V[items].reshape(-1, 10, k); S = np.einsum("eik,ejk->eij", Vi, Vi); S[:, np.arange(10), np.arange(10)] = 0
        for m in A:
            s = within((S * Q[m]).sum(2).ravel()); acc[m] = acc[m] + within(s - (s @ h) / (h @ h) * h)
    col = within(sum(within(v) for v in acc.values()))
    np.save(f"vin/out/vincent_slateatt{'lf' if LF else ''}_{side}.npy", col.astype(np.float32)); print(side, "saved", col.std())
