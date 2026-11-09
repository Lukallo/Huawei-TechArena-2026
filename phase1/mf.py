#!/usr/bin/env python3
"""Logistic matrix factorization trained directly on impressions (shown vs clicked).

score(u, i, event) = b0 + b_u + b_i + q_i . (p_u + mean_k y_{h_k})

where h_k are the items in the event's click history (SVD++-style "history tower").
Trained with mini-batch Adam in plain numpy, using only labelled rows with time < c.

  python mf.py   # quick check: single-feature AUC on the day-6 validation set
"""
import time

import numpy as np

F32 = np.float32


def _scatter(idx, vals, n):
    """Sum rows of vals (m x d) into an (n x d) array by idx."""
    out = np.empty((n, vals.shape[1]), F32)
    for j in range(vals.shape[1]):
        out[:, j] = np.bincount(idx, weights=vals[:, j], minlength=n)
    return out


class Adam:
    def __init__(self, params, lr):
        self.p, self.lr, self.t = params, lr, 0
        self.m = [np.zeros_like(x) for x in params]
        self.v = [np.zeros_like(x) for x in params]

    def step(self, grads, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        a = self.lr * np.sqrt(1 - b2 ** self.t) / (1 - b1 ** self.t)
        for p, g, m, v in zip(self.p, grads, self.m, self.v):
            m *= b1; m += (1 - b1) * g
            v *= b2; v += (1 - b2) * g * g
            p -= a * m / (np.sqrt(v) + eps)


def train_mf(u, i, y, ev, Hev, n_users, n_items, dim=16, epochs=6, batch=50_000, lr=0.01,
             reg=0.02, use_hist=True, use_user=True, seed=0, log=print, eval_fn=None):
    """u, i, y, ev: per-row arrays; Hev: per-event padded history items (events x 20, -1 = none)."""
    rng = np.random.default_rng(seed)
    P = (rng.standard_normal((n_users, dim)) * 0.1).astype(F32)
    Q = (rng.standard_normal((n_items, dim)) * 0.1).astype(F32)
    Y = (rng.standard_normal((n_items, dim)) * 0.1).astype(F32)
    bu = np.zeros((n_users, 1), F32); bi = np.zeros((n_items, 1), F32)
    b0 = np.array([[np.log(y.mean() / (1 - y.mean()))]], F32)
    params = [P, Q, Y, bu, bi, b0]
    opt = Adam(params, lr)
    n = len(y)
    for ep in range(epochs):
        t0 = time.time(); order = rng.permutation(n); tot = 0.0
        for s in range(0, n, batch):
            r = order[s:s + batch]
            ub, ib, yb = u[r], i[r], y[r]
            pu, qi = P[ub], Q[ib]
            if use_hist:
                hb = Hev[ev[r]]; ok = hb >= 0
                cnt = np.maximum(ok.sum(1, keepdims=True), 1).astype(F32)
                hsum = (Y[np.maximum(hb, 0)] * ok[:, :, None]).sum(1) / cnt
                rep = pu + hsum if use_user else hsum
            else:
                rep = pu
            z = b0[0, 0] + bu[ub, 0] + bi[ib, 0] + np.einsum("ij,ij->i", rep, qi)
            p = 1 / (1 + np.exp(-z))
            g = (p - yb).astype(F32) / len(r)
            tot += -np.sum(yb * np.log(p + 1e-9) + (1 - yb) * np.log(1 - p + 1e-9))
            gP = _scatter(ub, g[:, None] * qi + (reg / len(r)) * pu, n_users) if use_user else np.zeros_like(P)
            gQ = _scatter(ib, g[:, None] * rep + (reg / len(r)) * qi, n_items)
            if use_hist:
                gh = (g[:, None] * qi) / cnt  # gradient w.r.t. each history item's Y
                hi = hb[ok]
                gY = _scatter(hi, np.repeat(gh, ok.sum(1), axis=0), n_items)
                gY += (reg / len(r)) * Y * np.bincount(hi, weights=np.repeat(1 / cnt[:, 0], ok.sum(1)), minlength=n_items).astype(F32)[:, None]
            else:
                gY = np.zeros_like(Y)
            gbu = np.bincount(ub, weights=g, minlength=n_users).astype(F32)[:, None]
            gbi = np.bincount(ib, weights=g, minlength=n_items).astype(F32)[:, None]
            opt.step([gP, gQ, gY, gbu, gbi, np.array([[g.sum()]], F32)])
        extra = eval_fn(dict(P=P, Q=Q, Y=Y, bu=bu, bi=bi, b0=b0)) if eval_fn else ""
        log(f"    mf epoch {ep+1}/{epochs}: logloss {tot/n:.5f} ({time.time()-t0:.0f}s) {extra}")
    if not use_user:
        P[:] = 0
    return dict(P=P, Q=Q, Y=Y, bu=bu, bi=bi, b0=b0)


def score_mf(M, u, i, H, use_hist=True):
    rep = M["P"][u]
    if use_hist:
        ok = H >= 0
        cnt = np.maximum(ok.sum(1, keepdims=True), 1).astype(F32)
        rep = rep + (M["Y"][np.maximum(H, 0)] * ok[:, :, None]).sum(1) / cnt
    dot = np.einsum("ij,ij->i", rep, M["Q"][i])
    return M["b0"][0, 0] + M["bu"][u, 0] + M["bi"][i, 0] + dot, dot


if __name__ == "__main__":
    import sys
    from sklearn.metrics import roc_auc_score
    sys.argv = sys.argv[:1]
    import pipeline as pl_
    T, NU, NI, DAY, T0 = pl_.T, pl_.NU, pl_.NI, pl_.DAY, pl_.T0
    c = T0 + 6 * DAY
    allH, _, _ = pl_.padded_hist(T, np.arange(len(T["e_ts"])))
    m = T["r_ts"] < c
    u, i, y = T["r_user"][m], T["r_item"][m], T["r_click"][m].astype(F32)
    evs = pl_.first_events(c, T0 + 7 * DAY)
    sel = np.isin(T["r_ev"], evs)
    vu, vi, vy, vH = T["r_user"][sel], T["r_item"][sel], T["r_click"][sel], allH[T["r_ev"][sel]]
    def ev_fn(M, uh=True, uu=True):
        Mx = dict(M); Mx["P"] = M["P"] if uu else np.zeros_like(M["P"])
        s, d = score_mf(Mx, vu, vi, vH, uh)
        return f"val AUC {roc_auc_score(vy, s):.4f} dot {roc_auc_score(vy, d):.4f}"
    for kw in [dict(dim=12, use_hist=True, use_user=False, reg=0.02, epochs=6),
               dict(dim=12, use_hist=True, use_user=False, reg=0.002, epochs=6, lr=0.03)]:
        M = train_mf(u, i, y, T["r_ev"][m], allH, NU, NI, eval_fn=lambda M: ev_fn(M, True, kw["use_user"]), **kw)
        s, d = score_mf(M, vu, vi, vH, kw["use_hist"])
        print(kw, "val AUC score", round(roc_auc_score(vy, s), 4), "dot", round(roc_auc_score(vy, d), 4), flush=True)
