#!/usr/bin/env python3
"""vincent: day-6 (R152) versions of vincent's columns, rows = magpie_d6_rows (== box5_d6_rows, dec258b6), all inputs < C6.
  avg3pop_d6, avg3ctr_d6, agevi_d6 (as box/vincent_cols.py), slatesim_d6 (as box/vincent_slatesim.py),
  slateatt_d6: as box/vincent_slateatt.py but attraction q = softmax of the LABEL-FREE score z(t_svd24) + 0.3 z(pop)
  (the r6 pool members don't exist for d6 rows; on val this variant gave B176 +0.000043 4/4 P 0.95 vs +0.000064 member-weighted).
  pt3s2_d6 needs box4's s2pt at C6: pt3s2_d6 = within(within(avg3pop_d6) + within(s2pt_d6)).
  Prereq: SIDE=d6 python box/vincent_ixfeat.py; SIDE=d6 SLATE=1 ...; SIDE=d6 SLATE=1 MORE=1 ..."""
import sys; sys.path.insert(0, "box"); import numpy as np
from vincent_gate import within
T = np.load("data/train.npz"); C6 = 1737849600; R = np.load("vin/dl/magpie_d6_rows.npy"); items = T["r_item"][R].astype(np.int64)
F = dict(np.load("vin/feat_d6.npz")); z = lambda k: (F[k].astype(float) - F[k].mean()) / F[k].std()
c1 = lambda a, c: within((F[a].astype(float) - F[a].mean()) * (F[c].astype(float) - F[c].mean()))
out = {"avg3pop": within(c1("t_svd24", "pop") + c1("t_svd8", "pop") + c1("t_ppmi16", "pop")),
       "avg3ctr": within(c1("t_svd24", "ctr") + c1("t_svd8", "ctr") + c1("t_ppmi16", "ctr")),
       "agevi": within(z("iage") * (z("uev") + z("uclk") + z("ukeys") + z("hlen")) / 4)}
r_ts = T["e_ts"][T["r_ev"]]; w = np.bincount(T["r_item"][r_ts < C6], minlength=50000).astype(float)
att = z("t_svd24") + 0.3 * z("pop"); q = np.exp(att.reshape(-1, 10)); q = q[:, None, :] * (1 - np.eye(10))[None]; q /= q.sum(2, keepdims=True)
ss = 0; sa = 0
for src in ["svd8", "svd16", "svd24", "svd32", "svd48", "ppmi8", "ppmi16", "ppmi32"]:
    V = np.load(f"vin/V_{src}_d6.npy").astype(float); k = V.shape[1]
    mu = (V * w[:, None]).sum(0); mu /= np.linalg.norm(mu); h = within(V[items] @ mu)
    Vi = V[items].reshape(-1, 10, k); S = np.einsum("eik,ejk->eij", Vi, Vi); S[:, np.arange(10), np.arange(10)] = np.nan
    s = within(np.nanmean(S, 2).ravel()); ss = ss + within(s - (s @ h) / (h @ h) * h)
    S = np.nan_to_num(S); s = within((S * q).sum(2).ravel()); sa = sa + within(s - (s @ h) / (h @ h) * h)
out["slatesim"] = within(ss); out["slateattlf"] = within(sa)
for k, v in out.items(): np.save(f"vin/out/vincent_{k}_d6.npy", v.astype(np.float32)); print(k, v.shape)
