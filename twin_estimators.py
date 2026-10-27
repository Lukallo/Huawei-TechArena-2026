#!/usr/bin/env python3
"""How much can a better estimator recover? (docs/PROBE_TRANSFORMER.md section 10)

On a twin (ground truth known), fit each side by maximum likelihood on the sphere with the OTHER side fixed at the
truth, using every pre-cutoff event (clicks, skips and no-click events, with the true beta, gamma and c_u):
  users | true items : per-user MNL MLE, started from Rocchio      (compare: Rocchio 0.853, truth 0.901 at beta 6)
  items | true users : per-item MNL MLE, started from fine-tuned   (compare: fine-tuned 0.862)
Warm-up clicks (slates not logged) enter as click-only evidence. Projected gradient ascent on the unit sphere, all users (or items) at once. Reported: within-event AUC of the taste
term on the twin's VAL_DAY=4 clicked events and median cosine to truth. This bounds what a better estimator on one
side can gain when the other side is perfect; it is not a pipeline change.

  python twin_estimators.py data/twin_b6
"""
import sys
import time

import numpy as np

F32 = np.float32
DAY, T0 = 86400, 1737331200
c = T0 + 4 * DAY
D = sys.argv[1]; t0 = time.time()
T = dict(np.load(f"{D}/train.npz")); tr = np.load(f"{D}/truth.npz")
Ut, Vt, cu = tr["U"], tr["V"], tr["cu"]; beta, gamma = float(tr["params"][0]), float(tr["params"][1])
NU, NI = Ut.shape[0], Vt.shape[0]
log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)

o = np.argsort(T["r_ev"], kind="stable").reshape(-1, 10)
C = T["r_item"][o]; Y = T["r_click"][o].astype(F32); eu = T["e_user"]
hk = np.unique(np.repeat(np.arange(len(eu)), np.diff(T["h_off"])).astype(np.int64) * NI + T["h_item"])
REP = np.isin(np.arange(len(eu), dtype=np.int64)[:, None] * NI + C, hk).astype(F32)
pre = T["e_ts"] < c
Cp, Yp, Rp, up = C[pre], Y[pre], REP[pre], eu[pre]
log(f"{pre.sum():,} pre-cutoff events, beta {beta}, gamma {gamma:.3f}")

mv = np.where((T["e_ts"] >= c) & (T["e_ts"] < T0 + 7 * DAY))[0]
_, f = np.unique(eu[mv], return_index=True); ve = mv[f]
Cv, Yv = C[ve], Y[ve]; hv = Yv.max(1) == 1; uv = eu[ve]


def within(U, V):
    S = np.einsum("ed,ekd->ek", U[uv], V[Cv])[hv]; sc = (S * Yv[hv]).sum(1)[:, None]
    return float(((sc > S) + 0.5 * (sc == S)).sum(1).mean() / 9 - 1 / 18)


def probs(U, V):
    Z = beta * np.einsum("ed,ekd->ek", U[up], V[Cp]) + gamma * Rp
    mx = np.maximum(Z.max(1), cu[up]); ez = np.exp(Z - mx[:, None]); den = ez.sum(1) + np.exp(cu[up] - mx)
    return ez / den[:, None]


def sphere_ascent(X, grad_fn, steps=60, lr=0.5):
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    for s in range(steps):
        G, n = grad_fn(X)
        G = G / np.maximum(n, 1)[:, None]                                    # per-entity average gradient
        G -= (G * X).sum(1, keepdims=True) * X                               # tangent to the sphere
        X = X + lr * G; X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
    return X


def user_grad(U, V=None):
    V = Vt if V is None else V
    R = Yp - probs(U, V)                                                    # d loglik / d utility
    G = np.zeros((NU, 8), F32); np.add.at(G, up, beta * np.einsum("ek,ekd->ed", R, V[Cp]))
    np.add.at(G, wu, beta * V[wi])                                          # warm-up clicks (slates unseen)
    return G, np.bincount(up, minlength=NU) + np.bincount(wu, minlength=NU)


def item_grad(V, U=None):
    U = Ut if U is None else U
    R = Yp - probs(U, V)
    G = np.zeros((NI, 8), F32); np.add.at(G, Cp.ravel(), (beta * R[..., None] * U[up][:, None, :]).reshape(-1, 8))
    np.add.at(G, wi, beta * U[wu])                                          # warm-up clicks
    return G, np.bincount(Cp.ravel(), minlength=NI) + np.bincount(wi, minlength=NI)


# starting points: Rocchio users from true items (twin_swap.py), the pipeline's fine-tuned items
hu = eu[np.repeat(np.arange(len(eu)), np.diff(T["h_off"]))]
key = np.unique((hu.astype(np.int64) * NI + T["h_item"]) * 2**21 + (T["h_ts"] - T["h_ts"].min()) // 60)
lu = ((key // 2**21) // NI).astype(int); li = ((key // 2**21) % NI).astype(int); lt = (key % 2**21) * 60 + T["h_ts"].min()
k = lt < c; wm = lt < T0; wu, wi = lu[wm], li[wm]; lu, li = lu[k], li[k]
log(f"{wm.sum():,} warm-up clicks used as click-only evidence (gradient beta * v_click)")
ms = pre[T["r_ev"]] & (T["r_click"] == 0); su, si = T["r_user"][ms], T["r_item"][ms]
nc = np.bincount(lu, minlength=NU)[:, None]; ns = np.bincount(su, minlength=NU)[:, None]
Qa = np.zeros((NU, 8), F32); np.add.at(Qa, lu, Vt[li]); Qa /= np.maximum(nc, 1)
Qb = np.zeros((NU, 8), F32); np.add.at(Qb, su, Vt[si]); Qb /= np.maximum(ns, 1)
U0 = Qa - 0.8 * (ns / (ns + 50)) * Qb
Vf = np.load(f"{D}/ft_c{c}_k14_r0.4_c0.35_e8.npz")["V"]
Vc = Vf - Vf.mean(0); W = np.linalg.svd(Vc, full_matrices=False)[2][:8]
V0 = Vc @ W.T; V0 /= np.linalg.norm(V0, axis=1, keepdims=True)
Uo, _, Wo = np.linalg.svd(V0.T @ Vt); V0 = (V0 @ (Uo @ Wo)).astype(F32)
cosu = lambda U: np.median(np.einsum("ij,ij->i", U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-9), Ut)[nc[:, 0] > 0])
cosv = lambda V: np.median(np.einsum("ij,ij->i", V, Vt))

log(f"truth            within {within(Ut, Vt):.4f}")
log(f"Rocchio users    within {within(U0, Vt):.4f}  user cos {cosu(U0):.3f}   (items = truth)")
U1 = sphere_ascent(U0.copy(), user_grad)
log(f"MLE users        within {within(U1, Vt):.4f}  user cos {cosu(U1):.3f}   (items = truth)")
log(f"fine-tuned items within {within(Ut, V0):.4f}  item cos {cosv(V0):.3f}   (users = truth)")
V1 = sphere_ascent(V0.copy(), item_grad)
log(f"MLE items        within {within(Ut, V1):.4f}  item cos {cosv(V1):.3f}   (users = truth)")

# realistic: nothing known except beta, gamma, c_u. Start from the pipeline's items and Rocchio users built from them,
# then alternate item and user likelihood fits.
Qa = np.zeros((NU, 8), F32); np.add.at(Qa, lu, V0[li]); Qa /= np.maximum(nc, 1)
Qb = np.zeros((NU, 8), F32); np.add.at(Qb, su, V0[si]); Qb /= np.maximum(ns, 1)
Ua = Qa - 0.8 * (ns / (ns + 50)) * Qb; Va = V0.copy()
log(f"alternating, round 0 (pipeline: fine-tuned items + Rocchio users) within {within(Ua, Va):.4f}  "
    f"user cos {cosu(Ua):.3f}  item cos {cosv(Va):.3f}")
for r in range(1, 4):
    Va = sphere_ascent(Va, lambda X: item_grad(X, Ua), steps=30)
    Ua = sphere_ascent(Ua, lambda X: user_grad(X, Va), steps=30)
    log(f"alternating, round {r} within {within(Ua, Va):.4f}  user cos {cosu(Ua):.3f}  item cos {cosv(Va):.3f}")
