#!/usr/bin/env python3
"""box4 R112 (Marsellus 23:18): user-user co-click CF as a ROW offset, val side (pool va rows, cut C4).
Click sets < C4: logged clicks of train events with e_ts < C4 + history clicks (train + eval histories) with h_ts < C4, deduped (user, item).
Per val user: 20 nearest users by Jaccard of click sets (self excluded); row score = share of those 20 who clicked the candidate item.
Output ../box4_r98/r89/box4_r112_va.npy (pool va_rowidx order) + box4_r112_Rva.npy (= va_rowidx), and the kill check: partial corr of the
score's within-event part (z - event mean) with y - p(P4 base) (P4 val side = P2 + 0.147 m95 + 0.059 (z95 - m95); p = logistic fit on it).
  python box/box4_r112_uucf.py
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression

t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
C4, NI, K = 1737676800, 50000, 20; R89 = "../box4_r98/r89"
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
vri = Z["va_rowidx"]; y = Z["y_va"].astype(int)
ets = T["e_ts"]; r_ts = ets[T["r_ev"]]; ck = T["r_click"].astype(bool) & (r_ts < C4)
cu = [T["r_user"][ck].astype(np.int64)]; ci = [T["r_item"][ck].astype(np.int64)]
for D in (T, E):
    hu = np.repeat(D["e_user"].astype(np.int64), np.diff(D["h_off"])); m = D["h_ts"] < C4
    cu.append(hu[m]); ci.append(D["h_item"][m].astype(np.int64))
cu, ci = np.concatenate(cu), np.concatenate(ci); assert r_ts[ck].max() < C4
NU = int(max(cu.max(), T["r_user"].max())) + 1
key = np.unique(cu * NI + ci); M = sp.csr_matrix((np.ones(len(key), np.float32), (key // NI, key % NI)), shape=(NU, NI))
n = np.asarray(M.sum(1)).ravel(); MT = M.T.tocsr()
vu = T["r_user"][vri].astype(np.int64); vi = T["r_item"][vri].astype(np.int64); assert (r_ts[vri] >= C4).all()
users = np.unique(vu); log(f"click cells {len(key):,}, users {NU:,}, val users {len(users):,}")
NB = np.full((NU, K), -1, np.int64)
for s in range(0, len(users), 2000):
    b = users[s:s + 2000]; inter = (M[b] @ MT).toarray()                               # (b, NU) intersections
    jac = inter / np.maximum(n[b][:, None] + n[None, :] - inter, 1); jac[np.arange(len(b)), b] = -1; jac[:, n == 0] = -1
    top = np.argpartition(-jac, K, axis=1)[:, :K]; ok = np.take_along_axis(jac, top, 1) > 0
    NB[b] = np.where(ok, top, -1)
log("neighbours done")
nb = NB[vu]; valid = nb >= 0; kk = np.where(valid, nb, 0) * NI + vi[:, None]
hit = np.isin(kk, key) & valid; score = hit.sum(1) / np.maximum(valid.sum(1), 1)
log(f"score mean {score.mean():.4f}, share of rows with any neighbour click {(score > 0).mean():.4f}, users w/o neighbours {(valid.sum(1) == 0).mean():.4f}")
np.save(f"{R89}/box4_r112_va.npy", score.astype(np.float32)); np.save(f"{R89}/box4_r112_Rva.npy", vri)
# kill check: partial corr of the within-event part with y - p(P4 base)
ev = T["r_ev"][vri]; _, inv = np.unique(ev, return_inverse=True); cnt = np.bincount(inv)
zst = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))
z = zst(score); d = z - (np.bincount(inv, weights=z) / cnt)[inv]
import pandas as pd
r95v, r95r = np.load(f"{R89}/box5_r95clogit_va.npy").ravel(), np.load(f"{R89}/box5_r95clogit_Rva.npy")
z95 = zst(r95v[pd.Series(np.arange(len(r95r)), index=r95r).reindex(vri).values.astype(int)]); m95 = (np.bincount(inv, weights=z95) / cnt)[inv]
P4 = np.load(f"{R89}/box2_PROBE_P2_va.npy").ravel() + 0.147 * m95 + 0.059 * (z95 - m95)
p = LogisticRegression(max_iter=1000).fit(P4[:, None], y).predict_proba(P4[:, None])[:, 1]
pc = np.corrcoef(d, y - p)[0, 1]; log(f"KILL CHECK partial corr(within part, y - p(P4)) = {pc:.4f} (kill if < 0.05)")
from sklearn.metrics import roc_auc_score
log(f"R112 alone val AUC {roc_auc_score(y, score):.5f}")
