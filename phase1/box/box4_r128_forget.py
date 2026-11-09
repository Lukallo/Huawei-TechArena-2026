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
ct = k[:, 2] * 60; lastt = np.full(NU, -1, np.int64); np.maximum.at(lastt, u, ct)
for H in [int(x) for x in os.environ.get("HOURS", "").split(",") if x]:   # R128b real-time forgetting: weight exp(-age_hours / H), age vs C4
    age = (C4 - ct) / 3600.0; assert (age > 0).all()
    UH = np.zeros((NU, 8)); np.add.at(UH, u, np.exp(-age / H)[:, None] * V[it]); UH /= np.linalg.norm(UH, axis=1, keepdims=True) + 1e-12
    sH = np.where(has, (UH[vu_] * V[vi]).sum(1), 0.0); diff = sH - sR
    d = diff - evm(diff); d = d / (d.std() + 1e-12); m = evm(diff); m = (m - m.mean()) / (m.std() + 1e-12)
    from sklearn.metrics import roc_auc_score
    print(f"H {H}h: val AUC <u_H,v> {roc_auc_score(Z['y_va'], sH):.5f} vs Rocchio {roc_auc_score(Z['y_va'], sR):.5f}; within-part sd {diff.std():.4f}")
    np.save(f"{OUT}/m_H{H}.npy", m); np.save(f"{OUT}/d_H{H}.npy", d)
for L in (3, 5, 10):
    UL = np.zeros((NU, 8)); np.add.at(UL, u, np.exp(-kk / L)[:, None] * V[it]); UL /= np.linalg.norm(UL, axis=1, keepdims=True) + 1e-12
    sL = np.where(has, (UL[vu_] * V[vi]).sum(1), 0.0); diff = sL - sR
    d = diff - evm(diff); d = d / (d.std() + 1e-12); m = evm(diff); m = (m - m.mean()) / (m.std() + 1e-12)
    from sklearn.metrics import roc_auc_score
    print(f"L {L}: corr(u_L, u_R) over users {np.mean((UL * UR).sum(1)[n > 0]):.4f}; val AUC <u_L,v> {roc_auc_score(Z['y_va'], sL):.5f} vs Rocchio "
          f"{roc_auc_score(Z['y_va'], sR):.5f}; within-part sd {diff.std():.4f}")
    np.save(f"{OUT}/m_L{L}.npy", m); np.save(f"{OUT}/d_L{L}.npy", d)
print("R128 columns written")
