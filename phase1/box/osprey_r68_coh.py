#!/usr/bin/env python3
"""osprey R68c: where does real's extra history coherence come from? Per user (clicks < C4, deduped, first click time), the mean
pairwise cos of the user's clicked items (R10 sphfit at C4, each side its own) split into WARM-UP clicks (ts < T0) and IN-WINDOW clicks
(T0 <= ts < C4), and warm x in-window cross pairs; users with >= 4 clicks in the part; plus the share of warm-up clicks.
  DATA=<dir> V4=<sphfit C4> python box/osprey_r68_coh.py
"""
import os
import numpy as np
T0, C4, NU, NI = 1737331200, 1737676800, 54456, 50000
D = os.environ.get("DATA", "data"); T = np.load(f"{D}/train.npz"); E = np.load(f"{D}/eval.npz")
V = np.load(os.environ["V4"]).astype(np.float64); V /= np.linalg.norm(V, axis=1, keepdims=True)
hu = np.r_[np.repeat(T["e_user"], np.diff(T["h_off"])), np.repeat(E["e_user"], np.diff(E["h_off"]))].astype(np.int64)
hi = np.r_[T["h_item"], E["h_item"]].astype(np.int64); ht = np.r_[T["h_ts"], E["h_ts"]]
ck = T["r_click"] == 1
u = np.r_[hu, T["r_user"][ck]]; i = np.r_[hi, T["r_item"][ck]]; t = np.r_[ht, T["e_ts"][T["r_ev"][ck]]]
m = t < C4; u, i, t = u[m].astype(np.int64), i[m].astype(np.int64), t[m]
o = np.lexsort((t, i, u)); u, i, t = u[o], i[o], t[o]; f = np.r_[True, (u[1:] != u[:-1]) | (i[1:] != i[:-1])]; u, i, t = u[f], i[f], t[f]
w = t < T0
def coh(mask, minn=4):
    uu, ii = u[mask], i[mask]; S = np.zeros((NU, 8)); np.add.at(S, uu, V[ii]); n = np.bincount(uu, minlength=NU).astype(float)
    ok = n >= minn; c = ((S ** 2).sum(1) - n) / np.maximum(n * (n - 1), 1)    # mean pairwise cos = (|sum|^2 - n) / (n(n-1))
    return float(c[ok].mean()), int(ok.sum())
def cross():
    Sw = np.zeros((NU, 8)); np.add.at(Sw, u[w], V[i[w]]); Si = np.zeros((NU, 8)); np.add.at(Si, u[~w], V[i[~w]])
    nw = np.bincount(u[w], minlength=NU); ni = np.bincount(u[~w], minlength=NU); ok = (nw >= 4) & (ni >= 4)
    return float(((Sw * Si).sum(1)[ok] / (nw[ok] * ni[ok])).mean()), int(ok.sum())
print(f"{D}: clicks {len(u):,}, warm-up share {w.mean():.3f}")
print(f"  all       mean pairwise cos {coh(np.ones(len(u), bool))[0]:.4f} (users {coh(np.ones(len(u), bool))[1]:,})")
print(f"  warm-up   {coh(w)[0]:.4f} (users {coh(w)[1]:,})")
print(f"  in-window {coh(~w)[0]:.4f} (users {coh(~w)[1]:,})")
print(f"  cross     {cross()[0]:.4f} (users {cross()[1]:,})")
