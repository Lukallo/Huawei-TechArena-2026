#!/usr/bin/env python3
"""box4 R126 ('Team C', Marsellus 00:13): inverse-propensity-weighted history clicks inside the taste (Rocchio) user estimate.
Propensity of an item being SHOWN (slate frequency only, no taste): within stratum s = (6-hour block of day x user-activity bucket),
e_rel(i, s) = (share of slates in s that contain i + 1e-6) / mean over items shown in s; activity bucket = the user's train events < C4
{0-2, 3-9, 10+}. Each click < C4 (logged clicks of events < C4 + history clicks, train + eval histories) gets w = clip(1 / e_rel, 0.1, 10)
(the click's own time block; impressions from train slates < C4). u_ipw = unit(sum w v_i), v = R25 _r25gb1 at C4 (unit rows).
Row score on the pool va rows: cos(u_ipw, v_candidate); also the unweighted cos for reference. Writes the split columns (m, d of the
standardised probit-rank score) for box/box4_r115_gate.py.
  python box/box4_r126_ipw.py   -> box/work/box4_r126/{score,m,d}_va.npy
"""
import os

import numpy as np
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score

C4, NI = 1737676800, 50000; OUT = "box/work/box4_r126"; os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]; y = Z["y_va"]
V = np.load("box/work/k24r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
eu, ets = T["e_user"].astype(np.int64), T["e_ts"]; NU = int(max(eu.max(), E["e_user"].max())) + 1
pre = ets < C4; nev = np.bincount(eu[pre], minlength=NU); act = np.where(nev <= 2, 0, np.where(nev <= 9, 1, 2))
blk = lambda t: (t // 3600) % 24 // 6
# slate frequency per (stratum, item), from train slates < C4
r_ev = T["r_ev"]; r_ts = ets[r_ev]; rm = r_ts < C4
s_rows = blk(r_ts[rm]) * 3 + act[T["r_user"][rm].astype(np.int64)]; it = T["r_item"][rm].astype(np.int64)
nsl = np.bincount(blk(ets[pre]) * 3 + act[eu[pre]], minlength=12).astype(float)
cnt = np.bincount(s_rows * NI + it, minlength=12 * NI).reshape(12, NI) / np.maximum(nsl, 1)[:, None]
shown = cnt > 0; meanc = np.array([cnt[s][shown[s]].mean() if shown[s].any() else 1.0 for s in range(12)])
erel = (cnt + 1e-6) / meanc[:, None]
# clicks < C4 with their time and user
ck = T["r_click"].astype(bool) & rm
cu = [T["r_user"][ck].astype(np.int64)]; ci = [T["r_item"][ck].astype(np.int64)]; ct = [r_ts[ck]]
for D in (T, E):
    hu = np.repeat(D["e_user"].astype(np.int64), np.diff(D["h_off"])); mk = D["h_ts"] < C4
    cu.append(hu[mk]); ci.append(D["h_item"][mk].astype(np.int64)); ct.append(D["h_ts"][mk])
cu, ci, ct = np.concatenate(cu), np.concatenate(ci), np.concatenate(ct); assert ct.max() < C4
k = np.unique(np.stack([cu, ci, ct // 60], 1), axis=0); cu, ci, ct = k[:, 0], k[:, 1], k[:, 2] * 60
w = np.clip(1.0 / erel[blk(ct) * 3 + act[cu], ci], 0.1, 10.0)
Uw = np.zeros((NU, V.shape[1])); np.add.at(Uw, cu, w[:, None] * V[ci]); Uw /= np.linalg.norm(Uw, axis=1, keepdims=True) + 1e-12
Up = np.zeros((NU, V.shape[1])); np.add.at(Up, cu, V[ci]); Up /= np.linalg.norm(Up, axis=1, keepdims=True) + 1e-12
print(f"clicks < C4 {len(cu):,}; w quantiles q10/50/90 {np.round(np.quantile(w, [.1, .5, .9]), 3)}, clipped at 10 {(w >= 10).mean():.3f}, at 0.1 {(w <= 0.1).mean():.3f}")
vu = T["r_user"][vri].astype(np.int64); vi = T["r_item"][vri].astype(np.int64); assert (ets[r_ev[vri]] >= C4).all()
sw = (Uw[vu] * V[vi]).sum(1); sp = (Up[vu] * V[vi]).sum(1)
print(f"val AUC cos(u_ipw, v) {roc_auc_score(y, sw):.5f} vs unweighted {roc_auc_score(y, sp):.5f}; corr {np.corrcoef(sw, sp)[0, 1]:.4f}")
ev = r_ev[vri]; _, inv = np.unique(ev, return_inverse=True); c_ = np.bincount(inv)
q = norm.ppf(rankdata(sw) / (len(sw) + 1)); z = (q - q.mean()) / q.std(); m = (np.bincount(inv, weights=z) / c_)[inv]
np.save(f"{OUT}/score_va.npy", sw.astype(np.float32)); np.save(f"{OUT}/m_va.npy", m); np.save(f"{OUT}/d_va.npy", z - m)
print("R126 columns written")
