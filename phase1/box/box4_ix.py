#!/usr/bin/env python3
"""box4 interaction offsets (Marsellus 01:18 priority 1: simple interactions as WITHIN-slate offsets, after pop x taste).
On a side (val: cut C4, pool va rows; ev: cut C7, eval rows): taste = <u_Rocchio(clicks < cut incl. history), v_j>, v = R25 _r25gb1 at cut.
Interactions x = (A - mean) * (B - mean) with A, B from: pop (log1p item clicks < cut), shows (log1p item impressions < cut), ctr (item
beta-CTR < cut, m 50), age (log1p hours since the item's first impression < cut, at the event time), rep (candidate in the event's own
history), uact (log1p user events < cut), taste. Column = within-event part, standardised on its own side.
  SIDE=val|ev PAIRS=age:taste,rep:taste,ctr:taste,uact:taste,pop:uact python box/box4_ix.py  -> box/work/box4_ix/<pair>_{va,ev}.npy
"""
import os

import numpy as np

NI = 50000; OUT = "box/work/box4_ix"; os.makedirs(OUT, exist_ok=True); SIDE = os.environ.get("SIDE", "val")
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ts = T["e_ts"][T["r_ev"]]
if SIDE == "val":
    cut = 1737676800; R = Z["va_rowidx"]; D = T; users, items, evs = T["r_user"][R].astype(np.int64), T["r_item"][R].astype(np.int64), T["r_ev"][R]
else:
    cut = 1737936000; D = E; users, items, evs = E["r_user"].astype(np.int64), E["r_item"].astype(np.int64), E["r_ev"]
ets = D["e_ts"][evs]; assert ets.min() >= cut
V = np.load(f"box/work/k24r25/sphfit_c{cut}_k24_r25gb1.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
pre = r_ts < cut; clk = T["r_click"].astype(bool) & pre; ri = T["r_item"].astype(np.int64)
nclk = np.bincount(ri[clk], minlength=NI).astype(float); nshow = np.bincount(ri[pre], minlength=NI).astype(float)
g = nclk.sum() / nshow.sum(); ctr = (nclk + 50 * g) / (nshow + 50)
first = np.full(NI, np.inf); np.minimum.at(first, ri[pre], r_ts[pre].astype(float))
cu = [T["r_user"][clk].astype(np.int64)]; ci = [ri[clk]]
for S in (T, E):
    hu = np.repeat(S["e_user"].astype(np.int64), np.diff(S["h_off"])); mk = S["h_ts"] < cut; cu.append(hu[mk]); ci.append(S["h_item"][mk].astype(np.int64))
key = np.unique(np.concatenate(cu) * NI + np.concatenate(ci)); NU = int(max(key.max() // NI, users.max(), T["e_user"].max())) + 1
U = np.zeros((NU, 8)); np.add.at(U, key // NI, V[key % NI]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
uev = np.bincount(T["e_user"][T["e_ts"] < cut].astype(np.int64), minlength=NU).astype(float)
hk = np.unique(np.repeat(np.arange(len(D["e_ts"])), np.diff(D["h_off"])).astype(np.int64) * NI + D["h_item"].astype(np.int64))
F = {"taste": (U[users] * V[items]).sum(1), "pop": np.log1p(nclk[items]), "shows": np.log1p(nshow[items]), "ctr": ctr[items],
     "age": np.log1p(np.maximum(ets - np.where(np.isfinite(first[items]), first[items], ets), 0) / 3600.0),
     "rep": np.isin(evs.astype(np.int64) * NI + items, hk).astype(float), "uact": np.log1p(uev[users])}
_, inv = np.unique(evs, return_inverse=True); c = np.bincount(inv); assert (c == 10).all()
for pr in os.environ.get("PAIRS", "age:taste,rep:taste,ctr:taste,uact:taste,pop:uact").split(","):
    a, b = pr.split(":"); x = (F[a] - F[a].mean()) * (F[b] - F[b].mean())
    d = x - (np.bincount(inv, weights=x) / c)[inv]; d /= d.std() + 1e-12; m = (np.bincount(inv, weights=x) / c)[inv]; m = (m - m.mean()) / (m.std() + 1e-12)
    tag = pr.replace(":", "x"); np.save(f"{OUT}/{tag}_d_{'va' if SIDE == 'val' else 'ev'}.npy", d.astype(np.float32))
    np.save(f"{OUT}/{tag}_m_{'va' if SIDE == 'val' else 'ev'}.npy", m.astype(np.float32)); print(f"{SIDE} {pr}: corr(x, taste) {np.corrcoef(x, F['taste'])[0, 1]:+.3f}")
