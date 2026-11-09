#!/usr/bin/env python3
"""box5 interaction pairs as WITHIN-slate offsets (Marsellus 01:18, priority 1b; box4's box4_s2_poptaste.py structure). Per side
(val: cut C4, pool va_rowidx rows, events = train r_ev; ev: cut C7, eval.npz rows in r_rowid order, events = eval r_ev):
taste = <u_Rocchio, v_j>, u = unit sum of K24 production sphere vectors (box/work/k24/sphfit_c<cut>_k24_lw.npy) over the user's distinct
(user, item) clicks < cut (train clicks + train/eval history entries); then x = (s - mean s) * taste for
  irec  s = log1p hours since the item's last click < cut (never clicked: the max)
  urec  s = log1p hours since the user's last train event < cut (none: the max)
  rep   s = 1[candidate in the scored event's own history]
  act   s = log1p number of the user's train events < cut
  actclk s = log1p number of the user's distinct (user, item) clicks < cut (train clicks + history)
and (no taste)  popact x = (log1p clicks_j < cut - mean) * (log1p user events < cut - mean).
Each x is demeaned within its event and standardised on its side -> box/work/box5_ixn/box5_ixn_<name>_{va,ev}.npy.
  python box/box5_ixn.py
"""
import os

import numpy as np

NI = 50000; OUT = "box/work/box5_ixn"; os.makedirs(OUT, exist_ok=True); H = 3600.0
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ts = T["e_ts"][T["r_ev"]]


def hist_flag(D, evs, items):
    off = D["h_off"]; ue = np.unique(evs); n = off[ue + 1] - off[ue]
    idx = np.repeat(off[ue], n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    pairs = np.unique(np.repeat(ue.astype(np.int64), n) * NI + D["h_item"][idx].astype(np.int64))
    return np.isin(evs.astype(np.int64) * NI + items, pairs).astype(np.float64)


def side(cut, D, rows_users, rows_items, evs):
    V = np.load(f"box/work/k24/sphfit_c{cut}_k24_lw.npy").astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    pre = r_ts < cut; clk = T["r_click"].astype(bool) & pre
    cu = [T["r_user"][clk].astype(np.int64)]; ci = [T["r_item"][clk].astype(np.int64)]; ctm = [r_ts[clk].astype(np.int64)]
    for S in (T, E):
        hu = np.repeat(S["e_user"].astype(np.int64), np.diff(S["h_off"])); mk = S["h_ts"] < cut
        cu.append(hu[mk]); ci.append(S["h_item"][mk].astype(np.int64)); ctm.append(S["h_ts"][mk].astype(np.int64))
    cu, ci, ctm = np.concatenate(cu), np.concatenate(ci), np.concatenate(ctm)
    key = np.unique(cu * NI + ci); NU = int(max(key.max() // NI, rows_users.max())) + 1
    U = np.zeros((NU, 8)); np.add.at(U, key // NI, V[key % NI]); U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-12
    taste = (U[rows_users] * V[rows_items]).sum(1)
    last_i = np.full(NI, -np.inf); np.maximum.at(last_i, ci, ctm.astype(np.float64)); irec = np.log1p(np.where(np.isfinite(last_i), (cut - last_i) / H, np.nan))
    irec = np.where(np.isnan(irec), np.nanmax(irec), irec)
    eu = T["e_user"].astype(np.int64); pe = np.flatnonzero(T["e_ts"] < cut)
    last_u = np.full(NU, -np.inf); np.maximum.at(last_u, eu[pe], T["e_ts"][pe].astype(np.float64))
    urec = np.log1p(np.where(np.isfinite(last_u), (cut - last_u) / H, np.nan)); urec = np.where(np.isnan(urec), np.nanmax(urec), urec)
    nev = np.log1p(np.bincount(eu[pe], minlength=NU).astype(np.float64))
    pop = np.log1p(np.bincount(T["r_item"][clk].astype(np.int64), minlength=NI).astype(np.float64))
    rep = hist_flag(D, evs, rows_items)
    ncl = np.log1p(np.bincount(key // NI, minlength=NU).astype(np.float64))          # distinct (user, item) clicks < cut
    S_ = {"irec": irec[rows_items], "urec": urec[rows_users], "rep": rep, "act": nev[rows_users], "actclk": ncl[rows_users]}
    X = {k: (v - v.mean()) * taste for k, v in S_.items()}
    a, b = pop[rows_items], nev[rows_users]; X["popact"] = (a - a.mean()) * (b - b.mean())
    _, inv = np.unique(evs, return_inverse=True); c = np.bincount(inv); assert (c == 10).all()
    out = {}
    for k, x in X.items():
        d = x - (np.bincount(inv, weights=x) / c)[inv]; out[k] = d / d.std()
    return out, {"taste mean": taste.mean(), "rep share": rep.mean()}


vri = Z["va_rowidx"]; assert (r_ts[vri] >= 1737676800).all()
va, iv = side(1737676800, T, T["r_user"][vri].astype(np.int64), T["r_item"][vri].astype(np.int64), T["r_ev"][vri])
ev, ie = side(1737936000, E, E["r_user"].astype(np.int64), E["r_item"].astype(np.int64), E["r_ev"])
for k in va:
    assert np.isfinite(va[k]).all() and np.isfinite(ev[k]).all() and len(va[k]) == len(vri) and len(ev[k]) == len(E["r_rowid"])
    np.save(f"{OUT}/box5_ixn_{k}_va.npy", va[k].astype(np.float32)); np.save(f"{OUT}/box5_ixn_{k}_ev.npy", ev[k].astype(np.float32))
print("written", list(va), "| val", iv, "| ev", ie)
s2 = "box/work/box4_s2_files/box4_s2pt_va.npy"
if os.path.exists(s2):
    s = np.load(s2); print("corr vs box4_s2pt:", {k: round(float(np.corrcoef(v, s)[0, 1]), 3) for k, v in va.items()})
