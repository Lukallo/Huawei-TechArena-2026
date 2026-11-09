#!/usr/bin/env python3
"""box4 S2 offset files (pop x taste, the 4/4 variant: R25 V + click counts): within part of x = (log1p clicks_j < cut − mean) × <u_Rocchio, v_j>,
standardised on its own side. val: cut C4, pool va_rowidx rows, events = train r_ev; ev: cut C7, eval.npz rows (r_rowid order), events = eval r_ev.
-> box/work/box4_s2_files/box4_s2pt_{va,ev}.npy   (OFF=<va>:<ev>:0.023)
"""
import os

import numpy as np

NI = 50000; OUT = "box/work/box4_s2_files"; os.makedirs(OUT, exist_ok=True)
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ts = T["e_ts"][T["r_ev"]]


def side(cut, users, items, evs):
    V = np.load(f"box/work/k24r25/sphfit_c{cut}_k24_r25gb1.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    pre = r_ts < cut; clk = T["r_click"].astype(bool) & pre
    pop = np.log1p(np.bincount(T["r_item"][clk].astype(np.int64), minlength=NI))
    cu = [T["r_user"][clk].astype(np.int64)]; ci = [T["r_item"][clk].astype(np.int64)]
    for D in (T, E):
        hu = np.repeat(D["e_user"].astype(np.int64), np.diff(D["h_off"])); mk = D["h_ts"] < cut; cu.append(hu[mk]); ci.append(D["h_item"][mk].astype(np.int64))
    key = np.unique(np.concatenate(cu) * NI + np.concatenate(ci)); NU = int(max(key.max() // NI, users.max())) + 1
    U = np.zeros((NU, 8)); np.add.at(U, key // NI, V[key % NI]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
    taste = (U[users] * V[items]).sum(1); s = pop[items]; x = (s - s.mean()) * taste
    _, inv = np.unique(evs, return_inverse=True); c = np.bincount(inv); assert (c == 10).all()
    d = x - (np.bincount(inv, weights=x) / c)[inv]; return d / d.std()


vri = Z["va_rowidx"]; assert (r_ts[vri] >= 1737676800).all()
dva = side(1737676800, T["r_user"][vri].astype(np.int64), T["r_item"][vri].astype(np.int64), T["r_ev"][vri])
dev = side(1737936000, E["r_user"].astype(np.int64), E["r_item"].astype(np.int64), E["r_ev"])
assert np.isfinite(dva).all() and np.isfinite(dev).all() and len(dva) == len(vri) and len(dev) == len(E["r_rowid"])
old = np.load("box/work/box4_s2_clk/d_va.npy"); print("val side == the gated column:", np.allclose(old, dva), "| sd va / ev", dva.std(), dev.std())
np.save(f"{OUT}/box4_s2pt_va.npy", dva.astype(np.float32)); np.save(f"{OUT}/box4_s2pt_ev.npy", dev.astype(np.float32)); print("written")
