#!/usr/bin/env python3
"""box4 R128 click-indexed taste forgetting (Marsellus 00:33, Lee's sweep). Per user, clicks < C4 (logged clicks of events < C4 + history
clicks, train + eval; deduped on (user, item, minute)) ordered by time; k = clicks since (most recent k = 0);
u_L = unit(sum exp(-k / L) v_item), u_R = unit(sum v_item) (plain Rocchio); v = R25 _r25gb1 at C4 (unit).
Row offset = within-event part of <u_L, v_j> - <u_R, v_j> (standardised); its event mean is written as the m column for completeness.
  python box/box4_r128_forget.py   -> box/work/box4_r128/{m,d}_L{3,5,10}.npy
"""
import os

import numpy as np

C4, NI = 1737676800, 50000; OUT = "box/work/box4_r128"; os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]
V = np.load("box/work/k24r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
r_ts = T["e_ts"][T["r_ev"]]; ck = T["r_click"].astype(bool) & (r_ts < C4)
cu = [T["r_user"][ck].astype(np.int64)]; ci = [T["r_item"][ck].astype(np.int64)]; ct = [r_ts[ck]]
for D in (T, E):
    hu = np.repeat(D["e_user"].astype(np.int64), np.diff(D["h_off"])); mk = D["h_ts"] < C4
    cu.append(hu[mk]); ci.append(D["h_item"][mk].astype(np.int64)); ct.append(D["h_ts"][mk])
k = np.unique(np.stack([np.concatenate(cu), np.concatenate(ci), np.concatenate(ct) // 60], 1), axis=0)
k = k[np.lexsort((k[:, 2], k[:, 0]))]; u, it = k[:, 0], k[:, 1]; NU = int(u.max()) + 1
n = np.bincount(u, minlength=NU); last = np.r_[0, np.cumsum(n)][1:] - 1; kk = last[u] - np.arange(len(u))   # clicks since (0 = most recent)
assert (kk >= 0).all()
UR = np.zeros((NU, 8)); np.add.at(UR, u, V[it]); UR /= np.linalg.norm(UR, axis=1, keepdims=True) + 1e-12
vu = T["r_user"][vri].astype(np.int64); vi = T["r_item"][vri].astype(np.int64); has = vu < NU; vu_ = np.minimum(vu, NU - 1)
ev = T["r_ev"][vri]; _, inv = np.unique(ev, return_inverse=True); cnt = np.bincount(inv); evm = lambda x: (np.bincount(inv, weights=x) / cnt)[inv]
sR = np.where(has, (UR[vu_] * V[vi]).sum(1), 0.0)
print(f"clicks < C4 {len(u):,}, users {(n > 0).sum():,}, median clicks per user {np.median(n[n > 0]):.0f}")
for L in (3, 5, 10):
    UL = np.zeros((NU, 8)); np.add.at(UL, u, np.exp(-kk / L)[:, None] * V[it]); UL /= np.linalg.norm(UL, axis=1, keepdims=True) + 1e-12
    sL = np.where(has, (UL[vu_] * V[vi]).sum(1), 0.0); diff = sL - sR
    d = diff - evm(diff); d = d / (d.std() + 1e-12); m = evm(diff); m = (m - m.mean()) / (m.std() + 1e-12)
    from sklearn.metrics import roc_auc_score
    print(f"L {L}: corr(u_L, u_R) over users {np.mean((UL * UR).sum(1)[n > 0]):.4f}; val AUC <u_L,v> {roc_auc_score(Z['y_va'], sL):.5f} vs Rocchio "
          f"{roc_auc_score(Z['y_va'], sR):.5f}; within-part sd {diff.std():.4f}")
    np.save(f"{OUT}/m_L{L}.npy", m); np.save(f"{OUT}/d_L{L}.npy", d)
print("R128 columns written")
