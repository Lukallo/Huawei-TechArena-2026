#!/usr/bin/env python3
"""box4 R127 per-event SLATE INFORMATION (Marsellus 00:25, DeepSeek 'Team E'), val side on the pool va rows.
p_ej = P4's val-side score calibrated by a logistic fit (P4 = P2 + 0.147 m95 + 0.059 (z95 - m95)); outside option = the rest of the mass,
so the item weights are p_ej themselves. v_j = R25 _r25gb1 at C4 (unit, 8-d). vbar_e = sum p v / sum p;
I_e = sum_j p_ej (v_j - vbar_e)(v_j - vbar_e)^T;  info_e = logdet(I_e + 0.1 I_8).
(a) event-level column: info_e (broadcast);  (b) within column: info_e x (taste_ej - event mean taste), taste = cos(Rocchio u, v_j)
(u from clicks < C4 incl. history, R25 V). Pre-check: partial corr of info_e's event value with event has-click after residualising both on
(f24, R102, r95) event means. Writes m (= a) and d (= b) for box/box4_r115_gate.py.
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression

C4, NI = 1737676800, 50000; OUT = "box/work/box4_r127"; os.makedirs(OUT, exist_ok=True); R89 = "../box4_r98/r89"
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]; y = Z["y_va"].astype(int)
ev = T["r_ev"][vri]; _, inv = np.unique(ev, return_inverse=True); cnt = np.bincount(inv); evm = lambda v: np.bincount(inv, weights=v) / cnt
zst = lambda v: (lambda q: (q - q.mean()) / q.std())(norm.ppf(rankdata(v) / (len(v) + 1)))
rr = lambda f, r: (lambda a, b: a[pd.Series(np.arange(len(b)), index=b).reindex(vri).values.astype(int)])(np.load(f).ravel(), np.load(r))
z95 = zst(rr(f"{R89}/box5_r95clogit_va.npy", f"{R89}/box5_r95clogit_Rva.npy")); m95 = evm(z95)[inv]
P4 = np.load(f"{R89}/box2_PROBE_P2_va.npy").ravel() + 0.147 * m95 + 0.059 * (z95 - m95)
p = LogisticRegression(max_iter=1000).fit(P4[:, None], y).predict_proba(P4[:, None])[:, 1]
V = np.load("box/work/k24r25/sphfit_c1737676800_k24_r25gb1.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
items = T["r_item"][vri].astype(np.int64)
order = np.argsort(inv, kind="stable"); assert (np.bincount(inv) == 10).all()
P10 = p[order].reshape(-1, 10); Vv = V[items[order]].reshape(-1, 10, V.shape[1])
vbar = (P10[..., None] * Vv).sum(1) / P10.sum(1, keepdims=True); Dv = Vv - vbar[:, None, :]
I = np.einsum("ek,ekd,ekf->edf", P10, Dv, Dv) + 0.1 * np.eye(V.shape[1])[None]
info_ev = np.linalg.slogdet(I)[1]; info = np.empty(len(y)); info[order] = np.repeat(info_ev, 10)
# taste (Rocchio on R25 V, clicks < C4 incl. history)
r_ts = T["e_ts"][T["r_ev"]]; ck = T["r_click"].astype(bool) & (r_ts < C4)
cu = [T["r_user"][ck].astype(np.int64)]; ci = [T["r_item"][ck].astype(np.int64)]
for D in (T, E):
    hu = np.repeat(D["e_user"].astype(np.int64), np.diff(D["h_off"])); mk = D["h_ts"] < C4; cu.append(hu[mk]); ci.append(D["h_item"][mk].astype(np.int64))
key = np.unique(np.concatenate(cu) * NI + np.concatenate(ci)); NU = int(key.max() // NI) + 1
U = np.zeros((NU, V.shape[1])); np.add.at(U, key // NI, V[key % NI]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
vu = T["r_user"][vri].astype(np.int64); taste = np.where(vu < NU, (U[np.minimum(vu, NU - 1)] * V[items]).sum(1), 0.0)
tdm = taste - evm(taste)[inv]
# pre-check
F24 = np.load(f"{R89}/fm_f24_va.npy").ravel(); R102 = np.load(f"{R89}/box3_r102_va.npy").ravel()
Xe = np.column_stack([np.ones(len(cnt)), evm(F24), evm(R102), evm(z95)]); hc = np.bincount(inv, weights=y) > 0
res = lambda v: v - Xe @ np.linalg.lstsq(Xe, v, rcond=None)[0]
pc = np.corrcoef(res(evm(info)), res(hc.astype(float)))[0, 1]
print(f"info_e: mean {info_ev.mean():.3f} sd {info_ev.std():.3f}; corr with event has-click {np.corrcoef(evm(info), hc)[0, 1]:+.4f}; "
      f"PARTIAL corr (both residualised on f24 / R102 / r95 event means) {pc:+.4f} (kill < 0.02)")
a = (info - info.mean()) / info.std(); b = info * tdm; b = (b - b.mean()) / b.std()
np.save(f"{OUT}/m_va.npy", a); np.save(f"{OUT}/d_va.npy", b); print("R127 columns written")
