#!/usr/bin/env python3
"""box4 S2 (Team A slope variant, from wolf's R125 finding): global popularity x taste interaction as an offset.
row x_j = (log1p(showings_j < C4) - mean over val rows) * <u_Rocchio, v_j>, u from clicks < C4 incl. history, v = R25 _r25gb1 at C4.
Within part d = x - event mean (standardised); m = event mean (standardised). Gated by box/box4_r115_gate.py on P4.
"""
import os

import numpy as np

C4, NI = 1737676800, 50000; OUT = os.environ.get("OUT", "box/work/box4_s2"); os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz"); vri = Z["va_rowidx"]
V = np.load(os.environ.get("VF", "box/work/k24r25/sphfit_c1737676800_k24_r25gb1.npy")).astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
r_ts = T["e_ts"][T["r_ev"]]; pre = r_ts < C4
show = np.log1p(np.bincount(T["r_item"][pre].astype(np.int64), minlength=NI))
if os.environ.get("POP") == "clicks":
    show = np.log1p(np.bincount(T["r_item"][pre & T["r_click"].astype(bool)].astype(np.int64), minlength=NI))
ck = T["r_click"].astype(bool) & pre; cu = [T["r_user"][ck].astype(np.int64)]; ci = [T["r_item"][ck].astype(np.int64)]
for D in (T, E):
    hu = np.repeat(D["e_user"].astype(np.int64), np.diff(D["h_off"])); mk = D["h_ts"] < C4; cu.append(hu[mk]); ci.append(D["h_item"][mk].astype(np.int64))
key = np.unique(np.concatenate(cu) * NI + np.concatenate(ci)); NU = int(key.max() // NI) + 1
U = np.zeros((NU, 8)); np.add.at(U, key // NI, V[key % NI]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
vu = T["r_user"][vri].astype(np.int64); vi = T["r_item"][vri].astype(np.int64); vu_ = np.minimum(vu, NU - 1)
taste = np.where(vu < NU, (U[vu_] * V[vi]).sum(1), 0.0); s = show[vi]; x = (s - s.mean()) * taste
ev = T["r_ev"][vri]; _, inv = np.unique(ev, return_inverse=True); c = np.bincount(inv); em = (np.bincount(inv, weights=x) / c)[inv]
d = x - em; d /= d.std(); m = (em - em.mean()) / em.std()
print(f"log showings mean {s.mean():.3f} sd {s.std():.3f}; corr(x, taste) {np.corrcoef(x, taste)[0, 1]:.3f}; corr(x, show) {np.corrcoef(x, s)[0, 1]:.3f}")
np.save(f"{OUT}/m_va.npy", m); np.save(f"{OUT}/d_va.npy", d); print("S2 columns written")
