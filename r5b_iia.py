"""H8 twin null: the pt2_iia.py competitor-LSE regression, with the SAME estimator (ft k14 sphere vectors, Rocchio
users with skips, pre-cutoff log) on real data and on twins. Events = each user's first event at/after VAL_DAY=4."""
import os, sys
import numpy as np
from scipy.optimize import minimize_scalar
DATA = sys.argv[1]; DAY, T0 = 86400, 1737331200; c = T0 + 4 * DAY
T = np.load(f"{DATA}/train.npz"); E = np.load(f"{DATA}/eval.npz"); NU, NI = 54456, 50000
o = np.argsort(T["r_ev"], kind="stable"); cand = T["r_item"][o].reshape(-1, 10); yev = T["r_click"][o].reshape(-1, 10)
eu = T["e_user"]; ets = T["e_ts"]; hoff = T["h_off"]; nE = len(ets); h_ev = np.repeat(np.arange(nE), np.diff(hoff))
unit = lambda A: A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-9)
Vf = np.load(f"{DATA}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]; Vc = Vf - Vf.mean(0); V = unit(Vc @ np.linalg.svd(Vc, full_matrices=False)[2][:8].T)
hu = np.r_[eu[h_ev], E["e_user"][np.repeat(np.arange(len(E["e_ts"])), np.diff(E["h_off"]))]]
hi = np.r_[T["h_item"], E["h_item"]]; hts = np.r_[T["h_ts"], E["h_ts"]]
m = hts < c; key = np.unique(hu[m].astype(np.int64) * NI + hi[m]); Lu, Li = key // NI, key % NI
pre = np.flatnonzero(ets < c); sk = yev[pre] == 0
su = np.repeat(eu[pre], 10).reshape(-1, 10)[sk]; si = cand[pre][sk]
Qa = np.zeros((NU, 8)); np.add.at(Qa, Lu, V[Li]); Qb = np.zeros((NU, 8)); np.add.at(Qb, su, V[si])
nc = np.bincount(Lu, minlength=NU)[:, None]; ns = np.bincount(su, minlength=NU)[:, None]
U = Qa / np.maximum(nc, 1) - 0.8 * (ns / (ns + 50)) * Qb / np.maximum(ns, 1)
vev = np.flatnonzero((ets >= c) & (ets < T0 + 7 * DAY)); _, fi = np.unique(eu[vev], return_index=True); vev = vev[fi]
hk = np.unique(h_ev.astype(np.int64) * NI + T["h_item"]); rep = np.isin(vev[:, None].astype(np.int64) * NI + cand[vev], hk)
s = np.einsum("bd,bkd->bk", U[eu[vev]], V[cand[vev]]); Y = yev[vev]
if "--norm" in sys.argv: s = (s - s.mean(1, keepdims=True)) / (s.std(1, keepdims=True) + 1e-9)
has = Y.max(1) > 0
def nll(b):
    z = b * s[has] + 0.4 * rep[has]; return -((z * Y[has]).sum(1) - np.log(np.exp(z).sum(1))).mean()
beta = minimize_scalar(nll, bounds=(0.1, 30), method="bounded").x; u = beta * s + 0.4 * rep
lse = np.log(np.exp(u).sum(1, keepdims=True)); comp = np.log(np.maximum(np.exp(lse) - np.exp(u), 1e-300))
own, cmp_, y, none = u.ravel(), comp.ravel(), Y.ravel(), np.repeat(~has, 10)
sel = (y == 1) | none; X = np.c_[own[sel], cmp_[sel], np.ones(sel.sum())]; t = y[sel].astype(float); w = np.zeros(3)
for _ in range(30):
    p = 1 / (1 + np.exp(-X @ w)); H = (X * (p * (1 - p))[:, None]).T @ X; w += np.linalg.solve(H, X.T @ (t - p))
se = np.sqrt(np.diag(np.linalg.inv(H)))
print(f"{DATA:22s} beta {beta:.2f}  own {w[0]:.3f}  competitor {w[1]:+.3f} (se {se[1]:.3f})")
