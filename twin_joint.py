#!/usr/bin/env python3
"""Bayesian joint fit on the twin (docs/PROBE_TRANSFORMER.md section 13).

Plain alternating likelihood fits made both sides worse (section 10): each side overfits the other's errors. Here every
user and item gets a von Mises-Fisher prior centred on its starting estimate (pipeline's fine-tuned items, Rocchio
users), strength kappa0, so rarely seen entities barely move and often seen ones move freely: MAP of
  sum_events log P(choice | U, V) + kappa_u0 * sum_u u.u_init + kappa_v0 * sum_i v.v_init      on the unit sphere,
by alternating projected Newton-like steps (data gradient + prior gradient, scaled by 1 / (beta * n + kappa0)).
Warm-up clicks enter as click-only evidence (gradient beta * v). True beta, gamma, c_u (known in the twin).

Then a posterior-predictive touch for item uncertainty: score_j = u.v_j * n_j / (n_j + k), n_j = item's pre-cutoff
observations, which pulls poorly known items toward neutral.

Reported: taste-term within-event AUC on the twin's VAL_DAY=4 clicked events (pipeline start: 0.808 at beta 6) and
median cosine to truth.

  python twin_joint.py data/twin_b6
"""
import sys
import time

import numpy as np

F32 = np.float32
DAY, T0 = 86400, 1737331200
c = T0 + 4 * DAY
D = sys.argv[1]; t0 = time.time()
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
T = dict(np.load(f"{D}/train.npz")); tr = np.load(f"{D}/truth.npz")
Ut, Vt, cu = tr["U"], tr["V"], tr["cu"]; beta, gamma = float(tr["params"][0]), float(tr["params"][1])
NU, NI = Ut.shape[0], Vt.shape[0]

o = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
C = T["r_item"][o]; Y = T["r_click"][o].astype(F32); eu = T["e_user"]
hk = np.unique(np.repeat(np.arange(len(eu)), np.diff(T["h_off"])).astype(np.int64) * NI + T["h_item"])
REP = np.isin(np.arange(len(eu), dtype=np.int64)[:, None] * NI + C, hk).astype(F32)
pre = T["e_ts"] < c
Cp, Yp, Rp, up = C[pre], Y[pre], REP[pre], eu[pre]
Cf = Cp.ravel()
mv = np.where((T["e_ts"] >= c) & (T["e_ts"] < T0 + 7 * DAY))[0]
_, f = np.unique(eu[mv], return_index=True); ve = mv[f]
Cv, Yv = C[ve], Y[ve]; hv = Yv.max(1) == 1; uv = eu[ve]

hu = eu[np.repeat(np.arange(len(eu)), np.diff(T["h_off"]))]
key = np.unique((hu.astype(np.int64) * NI + T["h_item"]) * 2**21 + (T["h_ts"] - T["h_ts"].min()) // 60)
lu = ((key // 2**21) // NI).astype(int); li = ((key // 2**21) % NI).astype(int); lt = (key % 2**21) * 60 + T["h_ts"].min()
k = lt < c; wm = lt < T0; wu, wi = lu[wm], li[wm]; lu, li = lu[k], li[k]
ms = pre[T["r_ev"]] & (T["r_click"] == 0); su, si = T["r_user"][ms], T["r_item"][ms]
nc = np.bincount(lu, minlength=NU)[:, None]; ns = np.bincount(su, minlength=NU)[:, None]
n_u = np.bincount(up, minlength=NU) + np.bincount(wu, minlength=NU)
n_i = np.bincount(Cf, minlength=NI) + np.bincount(wi, minlength=NI)


def scatter(idx, vals, n):                                                   # fast np.add.at for (m, 8) values
    return np.stack([np.bincount(idx, weights=vals[:, d], minlength=n) for d in range(8)], 1).astype(F32)


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)


def probs(U, V):
    Z = beta * np.einsum("ed,ekd->ek", U[up], V[Cp]) + gamma * Rp
    mx = np.maximum(Z.max(1), cu[up]); ez = np.exp(Z - mx[:, None]); den = ez.sum(1) + np.exp(cu[up] - mx)
    return ez / den[:, None]


def within(U, V, w=None):
    S = np.einsum("ed,ekd->ek", U[uv], V[Cv])
    if w is not None:
        S = S * w[Cv]
    S = S[hv]; sc = (S * Yv[hv]).sum(1)[:, None]
    return float(((sc > S) + 0.5 * (sc == S)).sum(1).mean() / 9 - 1 / 18)


cosu = lambda U: np.median(np.einsum("ij,ij->i", unit(U), Ut)[nc[:, 0] > 0])
cosv = lambda V: np.median(np.einsum("ij,ij->i", unit(V), Vt))

Vf = np.load(f"{D}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]
Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:8]
V0 = unit(Vc @ W.T)
Uo, _, Wo = np.linalg.svd(V0.T @ Vt); V0 = (V0 @ (Uo @ Wo)).astype(F32)   # rotation only; rankings unchanged
Qa = scatter(lu, V0[li], NU) / np.maximum(nc, 1); Qb = scatter(su, V0[si], NU) / np.maximum(ns, 1)
U0 = unit(Qa - 0.8 * (ns / (ns + 50)) * Qb)
log(f"start (pipeline): within {within(U0, V0):.4f}  user cos {cosu(U0):.3f}  item cos {cosv(V0):.3f}")


def step_users(U, V, ku):
    R = Yp - probs(U, V)
    G = scatter(up, beta * np.einsum("ek,ekd->ed", R, V[Cp]), NU) + scatter(wu, beta * V[wi], NU) + ku * U0
    return unit(U + G / (beta * n_u + ku + 1e-9)[:, None])


def step_items(U, V, kv):
    R = Yp - probs(U, V)
    G = scatter(Cf, (beta * R[..., None] * U[up][:, None, :]).reshape(-1, 8), NI) + scatter(wi, beta * U[wu], NI) + kv * V0
    return unit(V + G / (beta * n_i + kv + 1e-9)[:, None])


for ku, kv in ((10, 10), (30, 30), (10, 60), (60, 10)):
    U, V = U0.copy(), V0.copy()
    for r in range(4):
        for _ in range(8):
            V = step_items(U, V, kv)
        for _ in range(8):
            U = step_users(U, V, ku)
    log(f"kappa_u0 {ku:3d} kappa_v0 {kv:3d}: within {within(U, V):.4f}  user cos {cosu(U):.3f}  item cos {cosv(V):.3f}")

for kk in (2, 5, 10, 20):
    log(f"item-uncertainty shrinkage k={kk:2d} on the pipeline start: within {within(U0, V0, n_i / (n_i + kk)):.4f}")
