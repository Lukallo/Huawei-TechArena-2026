#!/usr/bin/env python3
"""box4 R-hattori: user EXPOSURE TEMPERATURE beta_u (label-free): how popularity-tilted the slates SHOWN to the user are.
log p_j = log1p(item impressions < cut) (train slates < cut). Exponential-tilt moment estimate: if shown items ~ base · p^beta, then
E_shown[log p] ≈ m0 + beta · v0, so beta_u = (mean of log p over the items shown to u − m0) / v0, with m0, v0 the mean / var of log p
over ALL shown rows < cut. Items shown to u = every candidate of u's train slates < cut + the scored event's own slate (label-free).
Shrunk to 0 with n_u / (n_u + 20) (n_u = shown rows). Columns on a side: E = beta_u (event constant), W = beta_u × (log p_j − slate mean log p).
Also reports the half-split reliability (odd / even slates of each user < cut).
  SIDE=val|ev python box/box4_beta_u.py   -> box/work/box4_beta/{E,W}_{va,ev}.npy
"""
import os

import numpy as np

NI = 50000; OUT = "box/work/box4_beta"; os.makedirs(OUT, exist_ok=True); SIDE = os.environ.get("SIDE", "val")
T = np.load("data/train.npz"); E = np.load("data/eval.npz"); Z = np.load("adx/pool_rg/pool_r6_rg.npz")
r_ts = T["e_ts"][T["r_ev"]]
if SIDE == "val":
    cut = 1737676800; R = Z["va_rowidx"]; users, items, evs = T["r_user"][R].astype(np.int64), T["r_item"][R].astype(np.int64), T["r_ev"][R]
else:
    cut = 1737936000; users, items, evs = E["r_user"].astype(np.int64), E["r_item"].astype(np.int64), E["r_ev"].astype(np.int64)
pre = r_ts < cut; ri = T["r_item"].astype(np.int64); ru = T["r_user"].astype(np.int64)
lp = np.log1p(np.bincount(ri[pre], minlength=NI).astype(float))
m0, v0 = lp[ri[pre]].mean(), lp[ri[pre]].var()
NU = int(max(ru.max(), users.max(), E["e_user"].max())) + 1
s = np.bincount(ru[pre], weights=lp[ri[pre]], minlength=NU); n = np.bincount(ru[pre], minlength=NU).astype(float)
# half-split reliability: odd / even train events of the user < cut
ev_pre = T["r_ev"][pre]; par = ev_pre % 2
sa = np.bincount(ru[pre][par == 0], weights=lp[ri[pre]][par == 0], minlength=NU); na = np.bincount(ru[pre][par == 0], minlength=NU)
sb = np.bincount(ru[pre][par == 1], weights=lp[ri[pre]][par == 1], minlength=NU); nb = np.bincount(ru[pre][par == 1], minlength=NU)
ok = (na >= 20) & (nb >= 20); rel = np.corrcoef(sa[ok] / na[ok], sb[ok] / nb[ok])[0, 1]
# add the scored event's own slate
_, inv = np.unique(evs, return_inverse=True); c = np.bincount(inv); assert (c == 10).all()
own_s = np.bincount(inv, weights=lp[items]); own_u = np.zeros(len(c), np.int64); own_u[inv] = users
tot_s = s[own_u] + own_s; tot_n = n[own_u] + 10.0
beta = (tot_s / tot_n - m0) / v0 * (tot_n / (tot_n + 20.0))
Ecol = beta[inv]; lpi = lp[items]; dev = lpi - (np.bincount(inv, weights=lpi) / c)[inv]; Wcol = Ecol * dev
z = lambda v: (v - v.mean()) / (v.std() + 1e-12)
tag = "va" if SIDE == "val" else "ev"
np.save(f"{OUT}/E_{tag}.npy", z(Ecol).astype(np.float32)); np.save(f"{OUT}/W_{tag}.npy", z(Wcol).astype(np.float32))
print(f"{SIDE}: m0 {m0:.3f} v0 {v0:.3f}; beta_u mean {beta.mean():+.3f} sd {beta.std():.3f}; half-split reliability (users >= 20 rows per half) {rel:.3f} "
      f"(n {int(ok.sum())}); corr(E, log p) {np.corrcoef(Ecol, lpi)[0, 1]:+.3f}")
